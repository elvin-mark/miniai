#ifndef MINIAI_FFI_H
#define MINIAI_FFI_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MiniaiModel MiniaiModel;

typedef struct {
    float temperature;
    float top_p;
    int top_k;
    float min_p;
    float repeat_penalty;
    float frequency_penalty;
    float presence_penalty;
    int repeat_last_n;
} MiniaiGenParams;

typedef bool (*miniai_token_callback_fn)(const char *piece, int32_t token_id, void *user_data);

const char *miniai_last_error(void);

MiniaiModel *miniai_model_load(const char *filepath, int num_threads);
MiniaiModel *miniai_model_load_from_memory(const void *buffer, size_t size, int num_threads);
void miniai_model_free(MiniaiModel *model);

uint32_t miniai_model_arch(const MiniaiModel *model);
const char *miniai_model_arch_name(const MiniaiModel *model);

void miniai_model_set_kv_dtype(MiniaiModel *model, uint32_t dtype);
uint32_t miniai_model_get_kv_dtype(const MiniaiModel *model);
void miniai_model_reset_kv_cache(MiniaiModel *model);

int miniai_model_embedding_dim(const MiniaiModel *model);
bool miniai_model_embed_text(MiniaiModel *model, const char *text, int out_dim, float *out_embedding);
bool miniai_model_embed_image_memory(
    MiniaiModel *model, const uint8_t *image_data, size_t image_len, int out_dim, float *out_embedding);

bool miniai_model_generate(
    MiniaiModel *model,
    const char *prompt,
    int max_new_tokens,
    float temperature,
    float top_p,
    miniai_token_callback_fn callback,
    void *user_data);

bool miniai_model_generate_ex(
    MiniaiModel *model,
    const char *prompt,
    int max_new_tokens,
    const MiniaiGenParams *params,
    miniai_token_callback_fn callback,
    void *user_data);

int miniai_model_transcribe_wav(
    MiniaiModel *model, const uint8_t *wav_data, size_t wav_len, char *out_buf, size_t out_cap);

bool miniai_model_synthesize(
    MiniaiModel *model,
    const char *text,
    const char *voice,
    float speed,
    float **out_pcm,
    size_t *out_len,
    uint32_t *out_sample_rate);

void miniai_pcm_free(float *ptr, size_t len);

#ifdef __cplusplus
}
#endif

#endif // MINIAI_FFI_H
