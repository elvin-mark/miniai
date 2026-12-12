use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::JoinHandle;

const SPIN_COUNT: usize = 200_000;

type JobFn = unsafe fn(usize, usize, usize, *const ());

struct SharedState {
    num_threads: usize,
    lock: Mutex<()>,
    cv_work: Condvar,
    cv_done: Condvar,
    shutdown: AtomicBool,
    job_id: AtomicU64,
    active_workers: AtomicUsize,
    sleeping_workers: AtomicUsize,
    main_sleeping: AtomicBool,
    // Active job parameters (written before job_id release, read after job_id acquire)
    fn_ptr: AtomicUsize,
    ctx_ptr: AtomicUsize,
    end: AtomicUsize,
    chunk_size: AtomicUsize,
    current_index: AtomicUsize,
}

pub struct ThreadPool {
    shared: std::sync::Arc<SharedState>,
    workers: Vec<JoinHandle<()>>,
}

#[inline(always)]
fn cpu_pause() {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        std::hint::spin_loop();
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    {
        std::hint::spin_loop();
    }
}

fn worker_loop(shared: &SharedState, thread_id: usize) {
    let mut last_job_id = 0u64;
    loop {
        let mut got_work = false;
        for _ in 0..SPIN_COUNT {
            let job = shared.job_id.load(Ordering::Acquire);
            if job != last_job_id || shared.shutdown.load(Ordering::Acquire) {
                got_work = true;
                break;
            }
            cpu_pause();
        }

        if !got_work {
            shared.sleeping_workers.fetch_add(1, Ordering::SeqCst);
            let mut guard = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            while shared.job_id.load(Ordering::SeqCst) == last_job_id
                && !shared.shutdown.load(Ordering::SeqCst)
            {
                guard = shared
                    .cv_work
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            drop(guard);
            shared.sleeping_workers.fetch_sub(1, Ordering::SeqCst);
        }

        if shared.shutdown.load(Ordering::Acquire) {
            break;
        }

        last_job_id = shared.job_id.load(Ordering::Acquire);
        let raw_fn = shared.fn_ptr.load(Ordering::Acquire);
        let raw_ctx = shared.ctx_ptr.load(Ordering::Acquire) as *const ();
        let end = shared.end.load(Ordering::Acquire);
        let chunk = shared.chunk_size.load(Ordering::Acquire);
        // SAFETY: `fn_ptr` was written as a valid `JobFn` before `job_id` was incremented.
        let func: JobFn = unsafe { std::mem::transmute(raw_fn) };

        loop {
            let idx = shared.current_index.fetch_add(chunk, Ordering::Relaxed);
            if idx >= end {
                break;
            }
            let chunk_end = (idx + chunk).min(end);
            // SAFETY: `raw_ctx` points to a valid `F` for the duration of `parallel_for`.
            unsafe { func(idx, chunk_end, thread_id, raw_ctx) };
        }

        let remaining = shared.active_workers.fetch_sub(1, Ordering::SeqCst) - 1;
        if remaining == 0 && shared.main_sleeping.load(Ordering::SeqCst) {
            let _guard = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            shared.cv_done.notify_one();
        }
    }
}

impl ThreadPool {
    pub fn new(n_threads: usize) -> Self {
        let num_threads = if cfg!(target_arch = "wasm32") {
            1
        } else if n_threads == 0 {
            let logical = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let physical = if logical >= 8 { logical / 2 } else { logical };
            physical.clamp(1, 64)
        } else {
            n_threads.clamp(1, 64)
        };

        let shared = std::sync::Arc::new(SharedState {
            num_threads,
            lock: Mutex::new(()),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            shutdown: AtomicBool::new(false),
            job_id: AtomicU64::new(0),
            active_workers: AtomicUsize::new(0),
            sleeping_workers: AtomicUsize::new(0),
            main_sleeping: AtomicBool::new(false),
            fn_ptr: AtomicUsize::new(0),
            ctx_ptr: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            chunk_size: AtomicUsize::new(1),
            current_index: AtomicUsize::new(0),
        });

        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));
        for tid in 1..num_threads {
            let s = std::sync::Arc::clone(&shared);
            workers.push(std::thread::spawn(move || worker_loop(&s, tid)));
        }

        Self { shared, workers }
    }

    pub fn num_threads(&self) -> usize {
        self.shared.num_threads
    }

    pub fn parallel_for<F>(&self, start: usize, end: usize, chunk_size: usize, f: &F)
    where
        F: Fn(usize, usize, usize) + Sync,
    {
        if start >= end {
            return;
        }
        let total = end - start;
        let num_threads = self.shared.num_threads;
        if num_threads <= 1 || total <= 1 {
            f(start, end, 0);
            return;
        }

        let chunk = if chunk_size == 0 {
            total.div_ceil(num_threads * 4).max(1)
        } else {
            chunk_size
        };

        if total <= chunk {
            f(start, end, 0);
            return;
        }

        unsafe fn trampoline<F: Fn(usize, usize, usize) + Sync>(
            s: usize,
            e: usize,
            tid: usize,
            ctx: *const (),
        ) {
            // SAFETY: `ctx` is `&F` borrowed by `parallel_for` until all workers finish.
            let f = unsafe { &*ctx.cast::<F>() };
            f(s, e, tid);
        }

        let num_workers = num_threads - 1;
        let fn_addr = trampoline::<F> as *const () as usize;
        let ctx_addr = (f as *const F).cast::<()>() as usize;

        self.shared.fn_ptr.store(fn_addr, Ordering::Release);
        self.shared.ctx_ptr.store(ctx_addr, Ordering::Release);
        self.shared.end.store(end, Ordering::Release);
        self.shared.chunk_size.store(chunk, Ordering::Release);
        self.shared.current_index.store(start, Ordering::Release);
        self.shared
            .active_workers
            .store(num_workers, Ordering::SeqCst);
        self.shared.main_sleeping.store(false, Ordering::SeqCst);

        // Publish job
        self.shared.job_id.fetch_add(1, Ordering::SeqCst);
        if self.shared.sleeping_workers.load(Ordering::SeqCst) > 0 {
            let _guard = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv_work.notify_all();
        }

        // Main thread participates as thread 0
        loop {
            let idx = self.shared.current_index.fetch_add(chunk, Ordering::Relaxed);
            if idx >= end {
                break;
            }
            let chunk_end = (idx + chunk).min(end);
            f(idx, chunk_end, 0);
        }

        // Wait for workers
        let mut spins = 0usize;
        while self.shared.active_workers.load(Ordering::Acquire) > 0 {
            if spins < SPIN_COUNT {
                cpu_pause();
                spins += 1;
            } else {
                self.shared.main_sleeping.store(true, Ordering::SeqCst);
                let mut guard = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
                while self.shared.active_workers.load(Ordering::SeqCst) > 0 {
                    guard = self
                        .shared
                        .cv_done
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
                drop(guard);
                self.shared.main_sleeping.store(false, Ordering::SeqCst);
                break;
            }
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv_work.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

// Keep AtomicI64 import unused-free if needed later
const _: fn() = || {
    let _ = std::mem::size_of::<AtomicI64>();
};
