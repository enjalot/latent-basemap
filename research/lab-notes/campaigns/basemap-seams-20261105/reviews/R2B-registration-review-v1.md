# R2B resource continuation review

Passed for the prospective continuation in [R2B-v1.json](/home/enjalot/code/latent-labs/research/campaigns/basemap-seams-20261105/registrations/R2B-v1.json), SHA256 `575f327a37928a1f1b5cdcab748d5463beb6ae06cb108344e9e2c832cc4aec0e`.

The exact diff changes identity, status, registration time, the cost allocation and its continuation record. All scientific fields match the independently reviewed R2 registration: four L3 fits, 16 windows each, 16,384 successful updates per window, the same events, seeds, models, roles, truth, uncertainty and gates.

The four completed prefixes each reached 32 updates per window with no skips. Their receipts total **118.058497904 GPU-stage seconds** and **113.408308 CPU seconds**. Saved native-state round trips are reported; fresh continuation equality is not yet a completed observation. No prefix or charge is repeated.

The forecast reproduces **6207.871290950 seconds**, including the prefixes, the measured fixed terms, 1.25 variable/fixed headroom and a 600-second serving reserve. The inclusive 7,200-second ceiling leaves **992.128709050 seconds** beyond that forecast and **7081.941502096 seconds** available for new GPU-stage work. The original 5,400-second `cost_limited_unresolved` record stays immutable.

This is an internal 1,800-second increase, not an increase to the 39,600-GPU-second or 216,000-CPU-second tranche or its existing deadline. Short-prefix rates and a reserve are uncertain forecasts; they do not prove every remaining cost will fit. The manager retains the existing aggregate resource/stopping responsibility. No scientific result, promotion or family rejection is implied.

No material scientific objection remains. No arrays, models, protected data, GPU work, runtime or queue were touched. Incremental measured process/child CPU, including publication, is charged exactly once in [the accounting record](/data2/latent-basemap-research/seams-20261105/accounting/R2B-registration-review-v1.json); startup/model/tool and the final accounting tail remain unmetered.
