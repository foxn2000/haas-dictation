use std::ffi::{c_char, c_double, c_float, c_int, c_uint, c_void};

#[repr(C)]
pub struct LoadParams {
    _private: [u8; 0],
}
#[repr(C)]
pub struct Model {
    _private: [u8; 0],
}
#[repr(C)]
pub struct ModelInfo {
    _private: [u8; 0],
}
#[repr(C)]
pub struct Request {
    _private: [u8; 0],
}
#[repr(C)]
pub struct Result {
    _private: [u8; 0],
}

pub const OK: c_int = 0;
pub const INVALID_ARGUMENT: c_int = -1;
pub const INTERNAL: c_int = -8;
pub const CHUNK_LEN: c_uint = 50;
pub const KEYWORDS: c_uint = 60;
pub const KEYWORDS_ALPHA: c_uint = 61;
pub const KEYWORDS_GUARD: c_uint = 62;
pub const TRANSCRIPT_MODE: c_uint = 77;
pub const VOICEPRINT: c_uint = 86;
pub const STREAMING: c_uint = 87;

extern "C" {
    #[cfg(test)]
    fn speech_option_name(option: c_uint) -> *const c_char;
    pub fn speech_version() -> *const c_char;
    pub fn speech_log_set(
        callback: Option<unsafe extern "C" fn(c_uint, *const c_char, *mut c_void)>,
        user_data: *mut c_void,
    );
    pub fn speech_device_count() -> usize;
    pub fn speech_device_name(index: usize) -> *const c_char;
    pub fn speech_device_description(index: usize) -> *const c_char;
    pub fn speech_device_get_kind(index: usize, kind: *mut c_uint) -> c_int;
    pub fn speech_device_memory(index: usize, total: *mut u64, free_bytes: *mut u64) -> c_int;
    pub fn speech_load_params_new(params: *mut *mut LoadParams) -> c_int;
    pub fn speech_load_params_set_device(params: *mut LoadParams, device: *const c_char) -> c_int;
    pub fn speech_load_params_free(params: *mut LoadParams);
    pub fn speech_model_load(
        path: *const c_char,
        params: *const LoadParams,
        model: *mut *mut Model,
    ) -> c_int;
    pub fn speech_model_free(model: *mut Model);
    pub fn speech_model_get_info(model: *const Model, info: *mut *mut ModelInfo) -> c_int;
    pub fn speech_model_info_free(info: *mut ModelInfo);
    pub fn speech_model_info_name(info: *const ModelInfo) -> *const c_char;
    pub fn speech_model_info_device(info: *const ModelInfo) -> *const c_char;
    pub fn speech_request_new(model: *mut Model, request: *mut *mut Request) -> c_int;
    pub fn speech_request_free(request: *mut Request);
    pub fn speech_request_set_audio(
        request: *mut Request,
        samples: *const c_float,
        n_samples: usize,
        sample_rate: c_int,
    ) -> c_int;
    pub fn speech_request_set_string(
        request: *mut Request,
        option: c_uint,
        value: *const c_char,
    ) -> c_int;
    pub fn speech_request_set_float(
        request: *mut Request,
        option: c_uint,
        value: c_double,
    ) -> c_int;
    pub fn speech_request_set_bool(request: *mut Request, option: c_uint, value: c_int) -> c_int;
    pub fn speech_request_set_int(request: *mut Request, option: c_uint, value: i64) -> c_int;
    pub fn speech_transcribe(request: *mut Request) -> c_int;
    pub fn speech_request_result(request: *const Request) -> *const Result;
    pub fn speech_result_text(result: *const Result) -> *const c_char;
    pub fn speech_last_error() -> *const c_char;
    pub fn speech_last_error_option() -> *const c_char;
    #[allow(dead_code)] // Declared for future cancellation; no request handle escapes the safe API.
    pub fn speech_request_cancel(request: *mut Request);
}

#[test]
fn option_ids_match_linked_library() {
    for (id, name) in [
        (CHUNK_LEN, "chunk_len"),
        (KEYWORDS, "keywords"),
        (KEYWORDS_ALPHA, "keywords_alpha"),
        (KEYWORDS_GUARD, "keywords_guard"),
        (TRANSCRIPT_MODE, "transcript_mode"),
        (VOICEPRINT, "voiceprint"),
        (STREAMING, "streaming"),
    ] {
        assert_eq!(unsafe { super::copy_string(speech_option_name(id)) }, name);
    }
}
