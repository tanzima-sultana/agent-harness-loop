import os

import yaml


CONFIG_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "config.yaml")


def main():
    """
    Input: none (reads config/config.yaml).
    Output: none; prints every config section and its parameters.
    Entry point: loads the config so the loop can use it in later steps.
    """
    if not os.path.isfile(CONFIG_FILE_PATH):
        raise FileNotFoundError("Config file not found: " + CONFIG_FILE_PATH)

    with open(CONFIG_FILE_PATH, "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    if config is None:
        raise ValueError("Config file is empty: " + CONFIG_FILE_PATH)

    print("Loaded config from: " + CONFIG_FILE_PATH)
    for section_name in config:
        section_values = config[section_name]
        print("")
        print("[" + section_name + "]")
        print(section_values)


if __name__ == "__main__":
    main()
