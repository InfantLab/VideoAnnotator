import type { components } from '@/api/schema';

// API types for VideoAnnotator v1.3.0
// Types for enhanced server features: cancellation, validation, enhanced health

// =============================================================================
// ERROR HANDLING (v1.3.0)
// =============================================================================

/**
 * Field-level error detail from config validation
 */
export interface FieldError {
  field: string;
  message: string;
  error_code?: string;
  hint?: string;
}

/**
 * Enhanced error envelope (v1.3.0 standard format)
 * Supports both string errors and structured field errors
 */
export interface ErrorEnvelope {
  error: string | FieldError[];
  error_code?: string;
  request_id?: string;
  hint?: string;
}

/**
 * Parsed error for consistent UI display
 */
export interface ParsedError {
  message: string;
  code?: string;
  requestId?: string;
  hint?: string;
  fieldErrors?: FieldError[];
}

// =============================================================================
// SERVER CAPABILITIES (v1.3.0)
// =============================================================================

/**
 * Server capability detection result
 */
export interface ServerCapabilities {
  version: string;
  supportsJobCancellation: boolean;
  supportsConfigValidation: boolean;
  supportsEnhancedHealth: boolean;
  supportsEnhancedErrors: boolean;
  /** Whether the server needs a key; undefined from servers that don't say. */
  authRequired?: boolean;
  detectedAt: Date;
}

// =============================================================================
// CURRENT USER / AUTH (v1.5.0 - GET /api/v1/auth/me)
// =============================================================================

/**
 * The authenticated caller's own identity, including whether their token has
 * admin scope. Any authenticated caller can read this about themselves (never
 * a 403) - it's how the viewer knows in advance whether an admin-gated action
 * (like a pipeline extras install) will succeed, instead of finding out via a
 * bare 403 with no explanation. See specs/002-pipeline-extras-install.
 */
export interface CurrentUser {
  id: string | number;
  username: string;
  email: string;
  isAdmin: boolean;
}

// =============================================================================
// CONFIG VALIDATION
// =============================================================================

/** POST /api/v1/config/validate: errors and warnings, each naming its pipeline. */
export type ConfigValidationResult =
  components['schemas']['videoannotator__api__v1__config__ConfigValidationResponse'];

export type ValidationSeverity = 'error' | 'warning';

/** One error or warning as the panel shows it; severity is which list it came in. */
export interface ValidationIssue {
  field: string;
  message: string;
  severity: ValidationSeverity;
  code?: string | null;
  /** An error's hint or a warning's suggestion. */
  hint?: string | null;
}

export function validationIssues(result: ConfigValidationResult): ValidationIssue[] {
  return [
    ...result.errors.map((e) => ({ field: e.field, message: e.message, severity: 'error' as const, code: e.code, hint: e.hint })),
    ...result.warnings.map((w) => ({ field: w.field, message: w.message, severity: 'warning' as const, hint: w.suggestion })),
  ];
}

// =============================================================================
// ENHANCED HEALTH (v1.3.0)
// =============================================================================

/**
 * GPU status information
 */
export interface GpuStatus {
  available: boolean;
  device_name?: string;
  cuda_version?: string;
  memory_total?: number;
  memory_used?: number;
  memory_free?: number;
}

/**
 * Worker/queue status information
 */
export interface WorkerInfo {
  active_jobs: number;
  queued_jobs: number;
  max_concurrent_jobs: number;
  worker_status: 'idle' | 'busy' | 'overloaded';
}

/**
 * System diagnostics information
 */
export interface SystemDiagnostics {
  database: {
    status: 'healthy' | 'degraded' | 'unhealthy';
    message?: string;
  };
  storage: {
    status: 'healthy' | 'degraded' | 'unhealthy';
    disk_usage_percent?: number;
    message?: string;
  };
  ffmpeg: {
    available: boolean;
    version?: string;
  };
}

/**
 * Enhanced health check response (v1.3.0)
 */
export interface EnhancedHealthResponse {
  status: 'healthy' | 'degraded' | 'unhealthy';
  version: string;
  api_version: string;
  uptime_seconds: number;
  gpu_status?: GpuStatus;
  worker_info?: WorkerInfo;
  diagnostics?: SystemDiagnostics;
  message?: string;
  security?: { auth_required?: boolean };
}

/**
 * Legacy health response (v1.2.x compatibility)
 */
export interface LegacyHealthResponse {
  status: string;
  api_version?: string;
  videoannotator_version?: string;
  message?: string;
  security?: { auth_required?: boolean };
}

/**
 * Union type for health responses
 */
export type HealthResponse = EnhancedHealthResponse | LegacyHealthResponse;

// =============================================================================
// JOB MANAGEMENT (Extended for v1.3.0)
// =============================================================================

// =============================================================================
// CACHE KEYS (React Query)
// =============================================================================

/**
 * React Query cache key factories
 */
export const QueryKeys = {
  serverCapabilities: ['server', 'capabilities'] as const,
  health: ['server', 'health'] as const,
  jobs: ['jobs'] as const,
  job: (jobId: string) => ['jobs', jobId] as const,
  configValidation: (configHash: string) => ['config', 'validation', configHash] as const,
  pipelines: ['pipelines'] as const,
  currentUser: ['auth', 'me'] as const,
  ingestAccess: ['ingest', 'access'] as const,
} as const;

// =============================================================================
// TYPE GUARDS
// =============================================================================

/**
 * Type guard for enhanced health response
 */
export function isEnhancedHealthResponse(
  response: HealthResponse
): response is EnhancedHealthResponse {
  return 'uptime_seconds' in response || 'gpu_status' in response || 'worker_info' in response;
}

/**
 * Type guard for error envelope
 */
export function isErrorEnvelope(obj: unknown): obj is ErrorEnvelope {
  return (
    typeof obj === 'object' &&
    obj !== null &&
    'error' in obj
  );
}

/**
 * Type guard for field errors
 */
export function isFieldErrorArray(error: unknown): error is FieldError[] {
  return (
    Array.isArray(error) &&
    error.length > 0 &&
    typeof error[0] === 'object' &&
    'field' in error[0] &&
    'message' in error[0]
  );
}
