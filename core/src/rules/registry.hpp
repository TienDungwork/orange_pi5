// Rule type catalog (port of the class attributes of runner/aibox_runner/rules/*: RULE_TYPES, rule_requires,
// rule_optional, build_rule). Every type of the product is listed so camera planning (models, fps cap, decode size,
// plate interval) matches the Python runner exactly; only the C1 types (the face functions) have an implementation
// (`factory`), the others are planned but not run until C2.
#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../util.hpp"

namespace aibox {

class Rule;
struct RuleContext;

enum class RequiresKind {
    Classes,            // detect:<class> for config.classes (else default_classes)
    Face,               // detect:head|detect:person, face:detect, face:embed
    FireSmoke,          // detect:fire, detect:smoke
    ClassesPlate,       // classes + plate:detect, plate:read
    ClassesMaybePlate,  // classes (+ plate:detect, plate:read when config.read_plate)
    Helmet,             // detect:motorbike, helmet:detect (aioc no_helmet / overload_passenger)
};

struct RuleTypeInfo {
    std::string type, event_type, title, severity;
    std::vector<std::string> default_classes;
    double default_confidence = 0.5;
    double default_cooldown_s = 30.0;
    bool zone_required = false;
    bool per_object = false;
    std::optional<double> auto_fps_max;               // "theo camera" fps cap (face / plate functions: 15)
    std::optional<std::pair<int, int>> decode_snap;   // decoded frame size the rule needs (1920x1080)
    std::vector<std::string> optional_requires;
    RequiresKind requires_kind = RequiresKind::Classes;
    std::optional<double> zone_read_interval_s;       // plate_interval_for: with a polygon (plate rules)
    std::function<std::unique_ptr<Rule>(const json& rule, std::shared_ptr<RuleContext> ctx)> factory;  // null = C2
};

const std::vector<RuleTypeInfo>& rule_types();
const RuleTypeInfo* rule_type(const std::string& type);

std::vector<std::string> requires_for(const RuleTypeInfo& info, const json& cfg);
// Vehicle classes of the single vehicle model (manifest vehicle_det: car, motorbike). Rule configs saved before
// 2026-10-23 may ask for bus / truck (-> car) or bicycle (dropped); duplicates removed, order kept.
std::vector<std::string> normalize_classes(const std::vector<std::string>& classes);
// config.classes normalised; empty / missing -> the type's default classes
std::vector<std::string> config_classes(const RuleTypeInfo& info, const json& cfg);
// requirements with the same class mapping, inside "a|b" alternatives too; the old "detect:vehicle|" alternative of
// plate readers is dropped (vehicle_det provides detect:car / detect:motorbike directly)
std::vector<std::string> normalize_requires(const std::vector<std::string>& reqs);
std::vector<std::string> rule_requires(const json& rule);
// vehicle:attr (brand / colour / seats, an optional capability: no model = no attributes) for the functions whose events
// are about one car: the per-object types and the plate readers with "car" among their classes
bool uses_vehicle_attrs(const RuleTypeInfo& info, const json& cfg);
// optional capabilities of a rule (the type's optional_requires + vehicle:attr when uses_vehicle_attrs)
std::vector<std::string> rule_optional(const json& rule);
// engine plate read interval a rule wants (None = engine default); only plate readers define it
std::optional<double> plate_interval_for(const RuleTypeInfo& info, const json& cfg);
// nullptr for unknown types (logged) and for types not ported yet (logged once per rule id)
std::unique_ptr<Rule> build_rule(const json& rule, std::shared_ptr<RuleContext> ctx);

}  // namespace aibox
