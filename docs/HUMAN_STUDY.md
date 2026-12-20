# Agency perception pilot

Ten participants each rated 12 animations in randomized order. Every animation showed a moving blue dot and two stationary yellow markers. The survey concealed the generating condition and allowed replays.

## Rating task

The prompt contrasted an agent voluntarily moving toward a goal with an object pushed by external forces. The slider ranged from 0 (definitely an object) to 100 (definitely an agent), with 50 labeled unsure. Participants had to move the slider before advancing and could return it to 50. Each trial also recorded response time and an optional comment.

The original pilot used a local CSV download followed by a separate email return. The public demo retains the rating task and omits the request to email responses. A random session ID identifies each export. Email returns could identify senders, so individual responses remain private.

## Analysis

The analysis compared each clip's mean rating divided by 100 with the model posterior under equal prior probabilities. Pearson and Spearman correlations, prediction errors, and threshold agreement summarize the 12 comparisons. Standard errors describe variation across participants for each clip.

The human classification uses the mean rating, not a vote count. A mean of 50 is undecided. The distance of a mean rating from the midpoint measures how extreme the group average is. A polarized group can have the same average as a group of uncertain observers.

The [data schema](../data/human/README.md) describes the private inputs. The demo command generates a separate synthetic dataset for testing the workflow.
