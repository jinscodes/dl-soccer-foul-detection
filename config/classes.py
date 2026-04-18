# Class name <-> label index mappings (mirrored from sn-mvfoul/VARS model/config/classes.py)

EVENT_DICTIONARY_action_class = {
    "Tackling": 0,
    "Standing tackling": 1,
    "High leg": 2,
    "Holding": 3,
    "Pushing": 4,
    "Elbowing": 5,
    "Challenge": 6,
    "Dive": 7,
    "Dont know": 8,
}

INVERSE_EVENT_DICTIONARY_action_class = {v: k for k, v in EVENT_DICTIONARY_action_class.items()}

EVENT_DICTIONARY_offence_severity_class = {
    "No offence": 0,
    "Offence + No card": 1,
    "Offence + Yellow card": 2,
    "Offence + Red card": 3,
}

INVERSE_EVENT_DICTIONARY_offence_severity_class = {
    v: k for k, v in EVENT_DICTIONARY_offence_severity_class.items()
}

EVENT_DICTIONARY_offence_class = {
    "Offence": 0,
    "Between": 1,
    "No Offence": 2,
    "No offence": 2,  # alias
}

INVERSE_EVENT_DICTIONARY_offence_class = {0: "Offence", 1: "Between", 2: "No Offence"}

EVENT_DICTIONARY_severity_class = {
    "1.0": 0,
    "2.0": 1,
    "3.0": 2,
    "4.0": 3,
    "5.0": 4,
}

INVERSE_EVENT_DICTIONARY_severity_class = {
    0: "No card",
    1: "Borderline No/Yellow",
    2: "Yellow card",
    3: "Borderline Yellow/Red",
    4: "Red card",
}

EVENT_DICTIONARY_bodypart_class = {"Upper body": 0, "Under body": 1}

INVERSE_EVENT_DICTIONARY_bodypart_class = {0: "Upper body", 1: "Under body"}

# Aggregated dictionaries for convenient access
EVENT_DICTIONARY = {
    "action_class": EVENT_DICTIONARY_action_class,
    "offence_class": EVENT_DICTIONARY_offence_class,
    "severity_class": EVENT_DICTIONARY_severity_class,
    "bodypart_class": EVENT_DICTIONARY_bodypart_class,
    "offence_severity_class": EVENT_DICTIONARY_offence_severity_class,
}

INVERSE_EVENT_DICTIONARY = {
    "action_class": INVERSE_EVENT_DICTIONARY_action_class,
    "offence_class": INVERSE_EVENT_DICTIONARY_offence_class,
    "severity_class": INVERSE_EVENT_DICTIONARY_severity_class,
    "bodypart_class": INVERSE_EVENT_DICTIONARY_bodypart_class,
    "offence_severity_class": INVERSE_EVENT_DICTIONARY_offence_severity_class,
}

# Actions of interest for this project
TARGET_ACTIONS = {"Pushing", "Tackling"}
