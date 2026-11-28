# Card031: confirm half-scale3D on fresh complementary-corpus queries

Issued September12, after Card023's complete development pass and independent245-check audit, before selecting or scoring these queries. Autonomous window endsSeptember13 01:52:44UTC. Root owns CPU/GPU work; no additional training. GPU cap1200seconds including canary, encoder truth, inference and writes; both leases, globalVRAM<30GiB, hostRSS<48GiB. CPU work separate. Intended queue after029 and before030 once independently admitted. No automatic full-corpus projection or larger head.

## Fixed models and transfer question

Primary comparison is the exact400K-step2M3D half-strength Card023 model versus the exact matched ordinary Card018 model. The full-strength Card018 model is descriptive. Model hashes are inherited from the audited Card023 result before drawing new queries. No checkpoint, radius, mixture or precision search. StrictFP32 neural inference, TF32off, identical reference/query input contracts for allthree heads. This asks whether the mild scale correction transfers to previously uninspected inputs; it does not introduce a new source family or independently replicate training seeds.

The complete corpus has103816750 rows:19344847 pool rows plus84471903 complementary rows. The directory is historically named `pool-complement-88m`, but its actual complement is84.47M, not88M. All participating2M training rows are in the original pool.

## Freeze queries before projection

Draw1200 rows from EACH of the9 source labels in the complement manifest, seed31031, without replacement, fixed ordercc12m/coyo/synthetic-flux-klein/laion/commoncatalog-cc-by/diffusion-aesthetic-4k/synthetic-z-image/megalith10m/synthetic-flux-schnell. Total10800 queries, including the rare aesthetic source. Exclude original common reference/validation, all recent training/support arrays, the complete200K band survey, all250K Card021 teacher-probe IDs and its final confirmation queries, and allCard028/029 IDs. Treat IDs in the coherent103.8M namespace, never reuse Jina numeric IDs as image exclusions. Persist full source/exclusion hashes and ordered query IDs before any neural projection or quality. Any short source or ID violation stops admission without trimming or refilling.

Use the ORIGINAL common250K reference IDs and its storedFP16 encoder vectors castFP32 then L2 normalized. Fresh query inputs are original complement raw1536FP16 vectors castFP32 then L2 normalized. New exhaustiveFP32 encoder nearest15 truth, TF32off, with independently checked FP64 direct-distance neighbors on two predetermined queries/source; report boundary tolerance. Persist encoder radius from directFP64 distances to the selected15, avoiding norm-expansion cancellation in this diagnostic.

Freeze the original Card013 encoder-radius decile boundaries BEFORE new outcomes. Apply those same boundaries to new queries; require every decile has>=20 queries or stop the sparse guard as uninformative. Freeze200queries/source for a1800-query continuity panel using seed31032, before candidate coordinates. Compute its full-D cosine-neighbor ranks independently. Reference remains the original pool support, so this measures complementary-query placement relative to that support, not nearest-neighbor quality within the entire84.5M complement.

## Unchanged quality requirements

Primary radius Spearman gain>=.05 AND source-stratified paired95%CI lower bound>0. Require equal-nine B250/B2000 mean loss<=.005; eachsource loss<=.01; sparse8–10aggregate loss<=.005 and each original decile loss<=.01; continuity loss<=.005. All requirements compare half-strength versus ordinary and are ANDed. Bootstrap2000 source-stratified paired draws,seed31031. B250 positive gain is reported with its interval but is not a newly added promotion bar. Full-strength contrasts, B50/B100 and plots are descriptive.

Use true3D directFP64 low-dimensional retrieval with explicit boundary ties. Require actual GPU/CPU normalized-input/coordinate canary, finite3D outputs and ordered identity before full work; no2D truncation. Persist allcoordinates, truth, perquery recalls/radii, panel and strata, exact gate arithmetic and hashes. Independent post-result audit precedes a projection or larger-training allocation. A failure closes this confirmation as failed, without rerolling queries or changing strength. Old Card013/014/018 failures and Card023 development label remain unchanged. Card029's separately frozen bounded-update confirmation is independent and remains untouched.
