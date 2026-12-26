# SAC dissipation-burst suppression

Teacher-initialized soft actor-critic (SAC) used modes 5–7 and an effort penalty of λ = 0.1. The short-history actor used probe readings and previous actions. The deployment actor selected actions without solver forecasts. The teacher is shown as a separate comparator.

## Matched-flat development results

The panel used 16 matched pre-burst starts over four Lyapunov times. Burst occupancy is the fraction of time with dissipation D > 0.2. Improvement is flat minus controller integrated excess above 0.2. Brackets give paired 95% confidence intervals. The development gate required a positive lower confidence bound and no increase in burst occupancy. These checkpoints share the same development panel and training run.

| Controller | Controller burst occupancy | Flat burst occupancy | Paired improvement [95% CI] |
| --- | ---: | ---: | ---: |
| Constrained teacher | 3.90% | 19.81% | 0.340 [0.114, 0.595] |
| History SAC, 250k added solver steps | 26.41% | 35.87% | 0.182 [0.014, 0.400] |
| History SAC, 750k added solver steps | 27.74% | 38.23% | 0.218 [0.026, 0.427] |
| History SAC, 1M added solver steps | 19.65% | 33.18% | 0.265 [0.071, 0.481] |

## Independent evaluation

The selected 1M-step policy did not confirm an advantage on the independent starts. Burst occupancy was 5.96% for SAC and 5.58% for matched flat. Paired integrated-excess improvement was −0.116 [−0.567, 0.304]. Neither labeling approach in the subsequent resumed overnight sweep passed its development gate. Its fresh held-out set stayed sealed.


## Comparison movies

Each four-Lyapunov-time animation illustrates one matched development start with the controller, uncontrolled flow, and effort-matched flat forcing. The aggregate results above use all 16 starts.

### Constrained teacher

![Constrained teacher comparison](teacher.gif)

[Open MP4](teacher.mp4)

### History SAC at 250k steps

![History SAC at 250k steps comparison](history_sac_250k.gif)

[Open MP4](history_sac_250k.mp4)

### History SAC at 750k steps

![History SAC at 750k steps comparison](history_sac_750k.gif)

[Open MP4](history_sac_750k.mp4)

### History SAC at 1M steps

![History SAC at 1M steps comparison](history_sac_1000k.gif)

[Open MP4](history_sac_1000k.mp4)

## Data and code

- [Experiment data and code archive](sac_data_and_code.zip)
- [Movie provenance and replay checks](movie_provenance.json)
