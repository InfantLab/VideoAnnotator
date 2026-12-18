import type { components } from '@/api/schema';

// Submission batches (VideoAnnotator spec 008): the jobs carrying one batch_id,
// grouped by the server on read. Shapes from the server's OpenAPI schema.

type Schemas = components['schemas'];

export type BatchStatusCounts = Schemas['BatchStatusCounts'];
export type BatchSummary = Schemas['BatchSummaryResponse'];
export type BatchListResponse = Schemas['BatchListResponse'];
export type BatchSkippedJob = Schemas['BatchJobSkipped'];
export type BatchCancelResponse = Schemas['BatchCancelResponse'];
export type BatchRetryResponse = Schemas['BatchRetryResponse'];

/** True once every member job has reached a terminal state. */
export function isBatchFinished(batch: BatchSummary): boolean {
  return batch.total > 0 && batch.by_status.pending + batch.by_status.running === 0;
}

/** True while any member job could still be cancelled. */
export function isBatchCancellable(batch: BatchSummary): boolean {
  return batch.by_status.pending + batch.by_status.running > 0;
}

/** True when at least one member job is in a state batch-retry would act on. */
export function isBatchRetryable(batch: BatchSummary): boolean {
  return batch.by_status.failed + batch.by_status.cancelled > 0;
}

/**
 * Display name for a batch. Falls back to a description of its size rather
 * than exposing a raw uuid, which tells a researcher nothing.
 */
export function batchDisplayName(batch: BatchSummary): string {
  if (batch.batch_name) return batch.batch_name;
  return batch.total === 1 ? '1 video' : `${batch.total} videos`;
}
