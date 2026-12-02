mod array;
pub mod model;
pub mod observation;
pub mod search;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
