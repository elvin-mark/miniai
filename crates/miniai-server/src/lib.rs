pub mod agent;
pub mod config;
pub mod handlers;
pub mod http;

use config::{ServerConfig, ServerState};
use http::{read_http_request, send_error};
use miniai::error::{Error, Result};
use miniai::log::LogLevel;
use miniai::miniai_log;
use std::io::BufReader;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

pub struct ServerHandle {
    pub addr: SocketAddr,
    stop: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl ServerHandle {
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(self.addr);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

pub fn spawn_server(config: ServerConfig) -> Result<ServerHandle> {
    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&bind_addr).map_err(Error::Io)?;
    let addr = listener.local_addr().map_err(Error::Io)?;
    let state = Arc::new(ServerState::new(config)?);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);

    let join = std::thread::spawn(move || {
        for incoming in listener.incoming() {
            if stop_bg.load(Ordering::Acquire) {
                break;
            }
            let Ok(stream) = incoming else {
                continue;
            };
            let st = Arc::clone(&state);
            std::thread::spawn(move || {
                handle_connection(stream, st);
            });
        }
    });

    Ok(ServerHandle {
        addr,
        stop,
        join: Some(join),
    })
}

pub fn start_server(config: ServerConfig) -> Result<()> {
    let bind_addr = format!("{}:{}", config.host, config.port);
    let listener = TcpListener::bind(&bind_addr).map_err(Error::Io)?;
    let addr = listener.local_addr().map_err(Error::Io)?;
    let state = Arc::new(ServerState::new(config)?);
    let model_count = state.entries.read().map_or(0, |g| g.len());
    miniai_log!(
        LogLevel::Info,
        "miniai HTTP/SSE server listening on http://{addr} (backend={:?}, threads={}, models={})",
        miniai::kernels::active_backend(),
        state.config.threads,
        model_count
    );

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            handle_connection(stream, st);
        });
    }
    Ok(())
}

fn handle_connection(stream: TcpStream, state: Arc<ServerState>) {
    let Ok(write_clone) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let mut writer = write_clone;

    while let Ok(Some(req)) = read_http_request(&mut reader) {
        let keep_alive = req.keep_alive;
        if let Err(e) = handlers::dispatch(&mut writer, &req, &state) {
            if matches!(
                e.kind(),
                std::io::ErrorKind::BrokenPipe
                    | std::io::ErrorKind::ConnectionReset
                    | std::io::ErrorKind::ConnectionAborted
            ) {
                miniai_log!(
                    LogLevel::Debug,
                    "Client disconnected during {} {}: {}",
                    req.method,
                    req.path,
                    e
                );
            } else {
                miniai_log!(
                    LogLevel::Error,
                    "{} {} failed: {}",
                    req.method,
                    req.path,
                    e
                );
                let _ = send_error(&mut writer, 500, &e.to_string(), "server_error", false);
            }
            break;
        }
        if !keep_alive {
            break;
        }
    }
}
