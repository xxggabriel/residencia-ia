-- Read Plan -> campaign Final -> Unit Final -> selected_attempt; use those
-- exact partition IDs and each table receipt artifact_sha256 in the query. The injected partitions make the scan
-- independent of other attempts, including partial uploads and losing retries.
SELECT dataset, revision, protocol, model, policy, seed,
       version, batch, support, accuracy, macro_f1, log_loss
FROM prequential_replay_v1
WHERE campaign_id = '${campaign}' AND run_id = '${run}' AND attempt_key = '${attempt}'
  AND artifact_sha256 = '${replay_artifact_sha256}'
ORDER BY version, batch;

-- Array positions are one-based in Athena. Use the canonical class vocabulary
-- from the plan to decode probability positions and label/prediction indices.
SELECT sequence, event_id, label, prediction, probabilities, version, update_count, released_at
FROM prequential_factual_v1
WHERE campaign_id = '${campaign}' AND run_id = '${run}' AND attempt_key = '${attempt}'
  AND artifact_sha256 = '${factual_artifact_sha256}'
ORDER BY sequence;

SELECT detector, role, sequence, released_at, served_version,
       action, reason, promoted_version, cutoff, effective_from
FROM prequential_alarms_v1
WHERE campaign_id = '${campaign}' AND run_id = '${run}' AND attempt_key = '${attempt}'
  AND artifact_sha256 = '${alarms_artifact_sha256}'
ORDER BY released_at, detector, sequence;
