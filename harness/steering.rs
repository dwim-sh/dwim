use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

use crate::model::Model;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Feature {
    Rules,
    Reminders,
    Repeated,
    Monitor,
    Nudge,
    GoOn,
    StepsLeft,
    Closings,
    StartOver,
}

impl Feature {
    pub const ALL: [Feature; 9] = [
        Feature::Rules,
        Feature::Reminders,
        Feature::Repeated,
        Feature::Monitor,
        Feature::Nudge,
        Feature::GoOn,
        Feature::StepsLeft,
        Feature::Closings,
        Feature::StartOver,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Feature::Rules => "rules",
            Feature::Reminders => "reminders",
            Feature::Repeated => "repeated",
            Feature::Monitor => "monitor",
            Feature::Nudge => "nudge",
            Feature::GoOn => "go-on",
            Feature::StepsLeft => "steps-left",
            Feature::Closings => "closings",
            Feature::StartOver => "start-over",
        }
    }

    fn per_model(self) -> bool {
        matches!(self, Feature::Rules | Feature::Reminders)
    }

    fn bit(self) -> u32 {
        1 << self as u32
    }
}

impl FromStr for Feature {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Feature::ALL
            .into_iter()
            .find(|feature| feature.name() == name)
            .ok_or_else(|| {
                let valid = Feature::ALL.map(Feature::name).join(", ");
                format!("unknown steering feature '{name}' (expected one of: {valid})")
            })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Steering {
    off: u32,
}

impl Steering {
    pub fn from_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<Self, String> {
        let mut steering = Self::default();
        for name in names
            .into_iter()
            .map(str::trim)
            .filter(|name| !name.is_empty())
        {
            steering.off |= name.parse::<Feature>()?.bit();
        }
        Ok(steering)
    }

    pub fn steers(self, feature: Feature, model: Option<Model>) -> bool {
        self.off & feature.bit() == 0
            && (!feature.per_model() || model.is_some_and(Model::needs_steering))
    }

    pub fn off(self) -> impl Iterator<Item = Feature> {
        Feature::ALL
            .into_iter()
            .filter(move |feature| self.off & feature.bit() != 0)
    }

    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

impl FromStr for Steering {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Self::from_names(value.split(','))
    }
}

impl Serialize for Steering {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.off().map(Feature::name))
    }
}

impl<'de> Deserialize<'de> for Steering {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let names = Vec::<String>::deserialize(deserializer)?;
        Self::from_names(names.iter().map(String::as_str)).map_err(de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_an_unknown_feature_and_shows_valid_names() {
        let error = "nudge,goon".parse::<Steering>().unwrap_err();
        assert!(error.contains("goon"));
        assert!(error.contains("go-on"));
    }

    #[test]
    fn reads_names_with_spaces_and_a_trailing_comma() {
        let steering: Steering = " nudge, go-on,".parse().unwrap();
        assert_eq!(
            steering.off().collect::<Vec<_>>(),
            [Feature::Nudge, Feature::GoOn]
        );
    }

    #[test]
    fn steers_with_the_rules_only_a_model_that_needs_them() {
        let steering = Steering::default();
        assert!(steering.steers(Feature::Rules, Some(Model::InklingMini)));
        assert!(!steering.steers(Feature::Rules, None));
        assert!(steering.steers(Feature::Nudge, None));
        let off: Steering = "rules".parse().unwrap();
        assert!(!off.steers(Feature::Rules, Some(Model::InklingMini)));
    }

    #[test]
    fn keeps_what_is_off_through_json() {
        let steering: Steering = "go-on,nudge".parse().unwrap();
        let json = serde_json::to_string(&steering).unwrap();
        assert_eq!(serde_json::from_str::<Steering>(&json).unwrap(), steering);
        assert!(serde_json::from_str::<Steering>(r#"["goon"]"#).is_err());
    }
}
