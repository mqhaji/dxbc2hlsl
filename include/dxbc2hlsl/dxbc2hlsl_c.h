#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum dxbc2hlsl_mode_e {
  DXBC2HLSL_MODE_EXACT = 0,
  DXBC2HLSL_MODE_READABLE = 1,
} dxbc2hlsl_mode_t;

typedef struct dxbc2hlsl_options_s {
  int mode;             /* dxbc2hlsl_mode_t; default DXBC2HLSL_MODE_READABLE */
  int emit_debug_names; /* non-zero to include SDBG/SPDB metadata */
  int emit_comments;    /* non-zero to emit extra diagnostic comments */
} dxbc2hlsl_options_t;

typedef struct dxbc2hlsl_result_s {
  int ok;
  char* hlsl;
  size_t hlsl_len;
  char* entry_point;
  char* target_profile;
  char* error;
} dxbc2hlsl_result_t;

dxbc2hlsl_options_t dxbc2hlsl_default_options(void);

int dxbc2hlsl_decompile(const uint8_t* data, size_t size,
                        const dxbc2hlsl_options_t* options,
                        dxbc2hlsl_result_t* out_result);

void dxbc2hlsl_free_result(dxbc2hlsl_result_t* result);

/* Extracts the first embedded original HLSL source file from SDBG metadata.
 * Returns a malloc'd NUL-terminated string (free via dxbc2hlsl_free_string),
 * or NULL if no embedded source exists. */
char* dxbc2hlsl_extract_source(const uint8_t* data, size_t size,
                               size_t* out_len, char** out_filename);

void dxbc2hlsl_free_string(char* str);

#ifdef __cplusplus
}
#endif
