/**
 * Saved pipeline presets (VideoAnnotator spec 007): a named pipeline selection
 * plus its config, shared with everyone on the server. Shapes from the
 * server's OpenAPI schema.
 */
import type { components } from '@/api/schema';

type Schemas = components['schemas'];

export type Preset = Schemas['PresetResponse'];
export type PresetListResponse = Schemas['PresetListResponse'];
export type PresetCreateRequest = Schemas['PresetCreateRequest'];
export type PresetUpdateRequest = Schemas['PresetUpdateRequest'];
