/**
 * Saved datasets (VideoAnnotator specs 007, 018, 029): a named list of videos
 * (names, sizes, paths), never the videos themselves. Shapes from the server's
 * OpenAPI schema.
 */
import type { components } from '@/api/schema';

type Schemas = components['schemas'];

export type ManifestEntry = Schemas['VideoManifestEntry'];
/** What a new run on a project starts from (spec 029). */
export type ProjectSettings = Schemas['RunSettings'];
export type SavedDataset = Schemas['DatasetResponse'];
export type DatasetListResponse = Schemas['DatasetListResponse'];
export type DatasetCreateRequest = Schemas['DatasetCreateRequest'];
export type DatasetUpdateRequest = Schemas['DatasetUpdateRequest'];
export type ScannedVideo = Schemas['ScannedVideo'];
export type ServerFolderScan = Schemas['IngestScanResponse'];
/** A dataset video and the job whose stored copy can be reused (null: not on the server any more). */
export type StoredVideo = Schemas['StoredVideo'];
export type StoredVideosResponse = Schemas['StoredVideosResponse'];
export type DatasetRunRequest = Schemas['DatasetRunRequest'];
export type DatasetRunResponse = Schemas['DatasetRunResponse'];
