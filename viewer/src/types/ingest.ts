// Server-side folder ingest (VideoAnnotator `api/v1/ingest.py`): a job can
// reference a video where it already is on the server's disk, instead of an
// upload. Shapes from the server's OpenAPI schema.
import type { components } from '@/api/schema';

type Schemas = components['schemas'];

export type IngestDirectory = Schemas['IngestDirectory'];
export type IngestVideo = Schemas['IngestVideo'];
export type IngestBrowseResponse = Schemas['IngestBrowseResponse'];
export type IngestRequest = Schemas['IngestRequest'];
/** A file ingest declined to turn into a job, and why. */
export type IngestSkipped = Schemas['IngestSkipped'];
export type IngestResponse = Schemas['IngestResponse'];
/** A location, and the same location as the researcher's own machine shows it. */
export type FolderRef = Schemas['FolderRef'];
/** What this browser may do with videos on the server's machine (spec 022). */
export type IngestAccess = Schemas['IngestAccessResponse'];
/** A folder shared with VideoAnnotator when it started (spec 024). */
export type Share = Schemas['Share'];
export type Place = Schemas['Place'];

/**
 * Whether this server offers folder ingest to this client.
 *
 * The endpoint is admin-only and refuses callers that aren't on the server's
 * own machine, and older servers don't have it at all — so rather than
 * predicting any of that, we ask once and treat every failure the same way:
 * the feature is unavailable, upload is still there, say so plainly.
 */
export interface IngestAvailability {
  available: boolean;
  /** Why not, when we know — shown to explain the missing option. */
  reason?: string;
}
