# Participant data schema

This directory is reserved for private survey exports. Git ignores all contents except this file.

The browser exports seven columns.

```csv
participant_id,stimulus_id,agent_probability,trial_order,response_time_ms,comment,data_origin
```

The analysis requires participant and stimulus IDs, a rating from 0 to 100, and a data origin. The public survey marks practice downloads as `public_demo` to keep them separate from study records. The human workflow expects `human`. It checks for repeated participant–stimulus pairs and unknown stimulus IDs. The [public demonstration](../../README.md#quick-start) uses separate simulated records.
