/**
 * miniai — Zero-Dependency In-Browser WASM Inference Wrapper
 * 
 * Provides an idiomatic ES6 async wrapper around the compiled WebAssembly
 * engine (build/wasm/miniai.js and build/wasm/miniai.wasm).
 */

class MiniAIModel {
    /**
     * @param {Object} wasmModule - Emscripten runtime module
     * @param {number} handle - Pointer to opaque miniai_handle_t
     * @param {number} bufferPtr - Pointer to model buffer in WASM memory
     */
    constructor(wasmModule, handle, bufferPtr) {
        this.wasm = wasmModule;
        this.handle = handle;
        this.bufferPtr = bufferPtr;
        this._destroyed = false;
    }

    _assertActive() {
        if (this._destroyed) {
            throw new Error('MiniAIModel has already been destroyed');
        }
    }

    _allocUTF8(str) {
        if (typeof this.wasm.allocateUTF8 === 'function') {
            return this.wasm.allocateUTF8(str);
        }
        const len = this.wasm.lengthBytesUTF8(str) + 1;
        const ptr = this.wasm._malloc(len);
        this.wasm.stringToUTF8(str, ptr, len);
        return ptr;
    }

    /** Returns architecture integer ID */
    getArch() {
        this._assertActive();
        return this.wasm._miniai_get_arch(this.handle);
    }

    /** Returns architecture name string (e.g., 'bert', 'llama', 'whisper') */
    getArchName() {
        this._assertActive();
        const ptr = this.wasm._miniai_get_arch_name(this.handle);
        return this.wasm.UTF8ToString(ptr);
    }

    /** Model architecture information */
    getInfo() {
        this._assertActive();
        return {
            arch: this.getArch(),
            archName: this.getArchName(),
            hiddenDim: this.wasm._miniai_get_hidden_dim(this.handle),
            numLayers: this.wasm._miniai_get_num_layers(this.handle),
            numHeads: this.wasm._miniai_get_num_heads(this.handle),
            vocabSize: this.wasm._miniai_get_vocab_size(this.handle),
            maxSeqLen: this.wasm._miniai_get_max_seq_len(this.handle),
            weightsSize: this.wasm._miniai_get_weights_size(this.handle),
            kvDtype: this.wasm._miniai_get_kv_dtype(this.handle)
        };
    }

    /**
     * Set KV cache dtype: 0 = F32, 1 = Q8_0, 2 = Q4_0
     */
    setKvDtype(dtype) {
        this._assertActive();
        return Boolean(this.wasm._miniai_set_kv_dtype(this.handle, dtype));
    }

    _allocBytes(size) {
        const ptr = this.wasm._malloc(size);
        if (!ptr) {
            throw new Error(`WASM _malloc(${size}) failed`);
        }
        return ptr;
    }

    /**
     * Decode a raw BPE vocabulary piece (e.g. 'Ġ' -> ' ', 'Ċ' -> '\n')
     * @param {string} piece
     * @returns {string}
     */
    decodePiece(piece) {
        this._assertActive();
        if (!piece) return '';
        const piecePtr = this._allocUTF8(piece);
        const bufLen = 512;
        let outPtr = 0;
        try {
            outPtr = this._allocBytes(bufLen);
            const n = this.wasm._miniai_decode_piece(this.handle, piecePtr, outPtr, bufLen);
            if (n > 0) {
                return this.wasm.UTF8ToString(outPtr);
            }
            return piece;
        } finally {
            this.wasm._free(piecePtr);
            if (outPtr) this.wasm._free(outPtr);
        }
    }

    /**
     * Text generation (LLaMA / SmolLM2 / GPT-2)
     * @param {string} prompt 
     * @param {Object} [options]
     * @param {number} [options.maxTokens=128]
     * @param {number} [options.temperature=0.7]
     * @param {number} [options.topP=0.9]
     * @param {function(string, number): boolean} [options.onToken] - Streaming callback; return false to stop early
     * @returns {Promise<string>}
     */
    async generate(prompt, options = {}) {
        this._assertActive();
        const maxTokens = options.maxTokens ?? 128;
        const temperature = options.temperature ?? 0.7;
        const topP = options.topP ?? 0.9;
        const onToken = options.onToken;

        const promptPtr = this._allocUTF8(prompt);
        let fullText = '';

        try {
            if (typeof onToken === 'function' && this.wasm.addFunction) {
                const cbPtr = this.wasm.addFunction((piecePtr, tokenId, userData) => {
                    const rawPiece = this.wasm.UTF8ToString(piecePtr);
                    const piece = this.decodePiece(rawPiece);
                    fullText += piece;
                    const keepGoing = onToken(piece, tokenId);
                    return keepGoing === false ? 0 : 1;
                }, 'iiii');

                try {
                    this.wasm._miniai_generate(
                        this.handle, promptPtr, maxTokens, temperature, topP, cbPtr, 0
                    );
                } finally {
                    this.wasm.removeFunction(cbPtr);
                }
            } else {
                const maxBufLen = 65536;
                const outPtr = this._allocBytes(maxBufLen);
                try {
                    const ok = this.wasm._miniai_generate_text(
                        this.handle, promptPtr, maxTokens, temperature, topP, outPtr, maxBufLen
                    );
                    if (ok) {
                        fullText = this.wasm.UTF8ToString(outPtr);
                    }
                } finally {
                    this.wasm._free(outPtr);
                }
            }
        } finally {
            this.wasm._free(promptPtr);
        }

        return fullText;
    }

    /**
     * Compute sentence embedding vector (BERT / ModernBERT)
     * @param {string} text 
     * @returns {Float32Array}
     */
    embed(text) {
        this._assertActive();
        const dim = this.wasm._miniai_get_hidden_dim(this.handle);
        if (dim <= 0) {
            throw new Error('Model does not produce embeddings or invalid hidden dimension');
        }

        const textPtr = this._allocUTF8(text);
        let outPtr = 0;

        try {
            outPtr = this._allocBytes(dim * 4);
            const ok = this.wasm._miniai_embed(this.handle, textPtr, outPtr);
            if (!ok) {
                throw new Error('Embedding inference failed');
            }
            return new Float32Array(this.wasm.HEAPF32.subarray(outPtr / 4, outPtr / 4 + dim));
        } finally {
            this.wasm._free(textPtr);
            if (outPtr) this.wasm._free(outPtr);
        }
    }

    /**
     * Question Answering (DistilBERT SQuAD)
     */
    qa(context, question) {
        this._assertActive();
        const ctxPtr = this._allocUTF8(context);
        const qPtr = this._allocUTF8(question);
        const maxAns = 4096;
        let ansPtr = 0;

        try {
            ansPtr = this._allocBytes(maxAns);
            const ok = this.wasm._miniai_qa(this.handle, ctxPtr, qPtr, ansPtr, maxAns);
            if (!ok) return null;
            return this.wasm.UTF8ToString(ansPtr);
        } finally {
            this.wasm._free(ctxPtr);
            this.wasm._free(qPtr);
            if (ansPtr) this.wasm._free(ansPtr);
        }
    }

    /**
     * Vision image classification (ViT)
     * @param {Uint8Array} imageBytes 
     * @param {number} [topK=5]
     */
    classify(imageBytes, topK = 5) {
        this._assertActive();
        const imgPtr = this._allocBytes(imageBytes.byteLength);
        let outPtr = 0;

        try {
            this.wasm.HEAPU8.set(imageBytes, imgPtr);

            const structSize = 64 + 4 + 4; // miniai_classification_t: label[64], class_id, score
            outPtr = this._allocBytes(topK * structSize);

            const count = this.wasm._miniai_classify_memory(
                this.handle, imgPtr, imageBytes.byteLength, topK, outPtr, topK
            );
            if (count < 0) throw new Error('Classification inference failed');

            const results = [];
            for (let i = 0; i < count; i++) {
                const itemPtr = outPtr + i * structSize;
                const label = this.wasm.UTF8ToString(itemPtr);
                const classId = this.wasm.getValue(itemPtr + 64, 'i32');
                const score = this.wasm.getValue(itemPtr + 68, 'float');
                results.push({ label, classId, score });
            }
            return results;
        } finally {
            this.wasm._free(imgPtr);
            if (outPtr) this.wasm._free(outPtr);
        }
    }

    /**
     * Free WASM allocated memory and model resources
     */
    destroy() {
        if (this._destroyed) return;
        this._destroyed = true;

        if (this.handle) {
            this.wasm._miniai_destroy(this.handle);
            this.handle = 0;
        }
        if (this.bufferPtr) {
            this.wasm._free(this.bufferPtr);
            this.bufferPtr = 0;
        }
    }
}

/**
 * miniai WebAssembly Manager
 */
class MiniAI {
    /**
     * Initialize the WebAssembly module
     * @param {Object} [options]
     * @param {function(string, string): string} [options.locateFile]
     * @returns {Promise<MiniAI>}
     */
    static async init(options = {}) {
        let factory = null;
        if (typeof createMiniAIModule === 'function') {
            factory = createMiniAIModule;
        } else if (typeof window !== 'undefined' && typeof window.createMiniAIModule === 'function') {
            factory = window.createMiniAIModule;
        } else if (typeof globalThis !== 'undefined' && typeof globalThis.createMiniAIModule === 'function') {
            factory = globalThis.createMiniAIModule;
        } else {
            throw new Error('createMiniAIModule is not loaded. Please include build/wasm/miniai.js first.');
        }

        const wasmModule = await factory({
            locateFile: options.locateFile || ((path) => {
                if (typeof window !== 'undefined' && path.endsWith('.wasm')) {
                    return `build/wasm/${path}`;
                }
                if (typeof process !== 'undefined' && path.endsWith('.wasm')) {
                    try {
                        const pathMod = require('path');
                        const fsMod = require('fs');
                        const candidate = pathMod.join(__dirname, '..', 'build', 'wasm', path);
                        if (fsMod.existsSync(candidate)) return candidate;
                    } catch (_) {}
                }
                return path;
            }),
            ...options
        });

        return new MiniAI(wasmModule);
    }

    constructor(wasmModule) {
        this.wasm = wasmModule;
    }

    /**
     * Load model instance directly from an ArrayBuffer / Uint8Array
     * @param {ArrayBuffer|Uint8Array} buffer 
     * @param {number} [threads=1]
     * @returns {MiniAIModel}
     */
    loadModelFromBuffer(buffer, threads = 1) {
        const u8 = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
        const ptr = this.wasm._malloc(u8.byteLength);
        if (!ptr) {
            throw new Error(`Failed to allocate ${u8.byteLength} bytes in WASM memory`);
        }

        try {
            this.wasm.HEAPU8.set(u8, ptr);
            const handle = this.wasm._miniai_create_from_buffer(ptr, u8.byteLength, threads);
            if (!handle) {
                throw new Error('Failed to load model from buffer: invalid magic or corrupted .miniai container');
            }
            return new MiniAIModel(this.wasm, handle, ptr);
        } catch (err) {
            this.wasm._free(ptr);
            throw err;
        }
    }

    /**
     * Fetch model over HTTP and load into WASM
     * @param {string} url 
     * @param {Object} [options]
     * @param {function(number, number): void} [options.onProgress]
     * @param {number} [options.threads=1]
     * @returns {Promise<MiniAIModel>}
     */
    async loadModelFromUrl(url, options = {}) {
        const resp = await fetch(url);
        if (!resp.ok) {
            throw new Error(`Failed to download model from ${url}: HTTP ${resp.status}`);
        }

        const contentLength = Number(resp.headers.get('Content-Length') || 0);
        let buffer;

        if (options.onProgress && resp.body) {
            const reader = resp.body.getReader();
            const parts = [];
            let received = 0;

            while (true) {
                const { done, value } = await reader.read();
                if (done) break;
                parts.push(value);
                received += value.byteLength;
                options.onProgress(received, contentLength || received);
            }
            const combined = new Uint8Array(received);
            let offset = 0;
            for (const part of parts) {
                combined.set(part, offset);
                offset += part.byteLength;
            }
            buffer = combined.buffer;
        } else {
            buffer = await resp.arrayBuffer();
        }

        return this.loadModelFromBuffer(buffer, options.threads ?? 1);
    }
}

if (typeof window !== 'undefined') {
    window.MiniAI = MiniAI;
}
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { MiniAI, MiniAIModel };
}

export { MiniAI, MiniAIModel };
export default MiniAI;

