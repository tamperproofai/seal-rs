use std::fmt;

/// Convenient result alias for operations in `seal-runtime`.
pub type Result<T> = std::result::Result<T, SealError>;

/// Errors returned while loading or executing a `.seal` runtime artifact.
#[derive(Debug)]
pub enum SealError {
    /// Filesystem or path resolution error.
    Io(std::io::Error),
    /// Native shared library (`libmodelshield.dylib` / `libmodelshield.so`) could not be loaded.
    LibraryLoad(String),
    /// Required public C ABI symbol was missing from the runtime shared library.
    MissingSymbol(&'static str),
    /// Caller supplied invalid input arguments (e.g., empty prompt or NUL byte).
    InvalidArgument(&'static str),
    /// Native `.seal` runtime function returned a non-zero error code.
    RuntimeStatus {
        /// Name of the native runtime API call.
        op: &'static str,
        /// Integer status code returned by the runtime.
        code: i32,
    },
    /// Standalone `seal_cli` subprocess exited with an error status.
    ProcessFailed {
        /// Exit code returned by `seal_cli`.
        status: i32,
        /// Captured standard error output.
        stderr: String,
    },
}

impl fmt::Display for SealError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::LibraryLoad(msg) => write!(f, "failed to load Seal runtime library: {msg}"),
            Self::MissingSymbol(sym) => write!(f, "missing Seal runtime symbol `{sym}`"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::RuntimeStatus { op, code } => write!(f, "Seal runtime `{op}` failed (rc={code})"),
            Self::ProcessFailed { status, stderr } => {
                write!(f, "seal_cli exited with status {status}: {stderr}")
            }
        }
    }
}

impl std::error::Error for SealError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for SealError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}
