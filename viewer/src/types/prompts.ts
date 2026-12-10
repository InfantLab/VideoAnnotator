/** The prompt library (VideoAnnotator spec 020). Shapes from the server's OpenAPI schema. */
import type { components } from '@/api/schema';

type Schemas = components['schemas'];

export type LibraryPrompt = Schemas['PromptResponse'];
export type PromptListResponse = Schemas['PromptListResponse'];
export type PromptUpdateRequest = Schemas['PromptUpdateRequest'];
