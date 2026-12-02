use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

pub fn serialize<S, T, const N: usize>(array: &[T; N], serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
    T: Serialize,
{
    array.as_slice().serialize(serializer)
}

pub fn deserialize<'de, D, T, const N: usize>(deserializer: D) -> Result<[T; N], D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    let values = Vec::<T>::deserialize(deserializer)?;
    values.try_into().map_err(|values: Vec<T>| {
        D::Error::custom(format!("expected {N} entries, found {}", values.len()))
    })
}
