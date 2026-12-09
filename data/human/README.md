# Real participant data — PRIVATE

Place actual CSV exports from volunteers here. This directory is gitignored except README.
Do not collect names, emails, or other personal identifying details.

Each CSV must contain columns:
participant_id,stimulus_id,agent_probability,trial_order,response_time_ms,comment,data_origin

The supplied browser survey automatically creates this format, with data_origin=human.
The analyzer rejects duplicates and simulated rows in human mode.
