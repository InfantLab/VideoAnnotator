/**
 * Why a pipeline failed, in plain words, and what to do about it (UAT #81, #82).
 * The server's message is kept for "Details"; this says what it means.
 */

export interface FailureFix {
  label: string;
  to: string;
}

export interface FailureHelp {
  /** What went wrong, in one sentence. */
  reason: string;
  /** What to do next. */
  advice: string;
  /** Where that's done, when it's somewhere in the viewer. */
  fix?: FailureFix;
  /** Whether running it again, unchanged, can work. */
  retry: boolean;
}

const MODEL_SERVERS: FailureFix = { label: 'Model servers', to: '/settings#ask' };
const PIPELINES: FailureFix = { label: 'Pipelines', to: '/pipelines' };
const CONNECTION: FailureFix = { label: 'Settings', to: '/settings#connection' };

const ASK_AI = new Set(['vlm_annotation']);

interface Rule {
  test: RegExp;
  /** Only for these pipelines; any when absent. */
  pipelines?: Set<string>;
  help: (error: string) => FailureHelp;
}

const RULES: Rule[] = [
  {
    test: /server stopped|server process stopped|failed before (this step|it) finished/i,
    help: () => ({
      reason: 'The server stopped while this was running (a restart or a crash).',
      advice: 'Nothing is wrong with the video or the settings: run it again.',
      retry: true,
    }),
  },
  {
    test: /stopped before it finished/i,
    help: () => ({ reason: 'The run was stopped.', advice: 'Run it again to finish it.', retry: true }),
  },
  {
    test: /refused the key|unauthori[sz]ed|\b401\b|\b403\b|invalid api key/i,
    pipelines: ASK_AI,
    help: () => ({
      reason: 'The model server refused the key.',
      advice: 'Check the key for this server, then run it again.',
      fix: MODEL_SERVERS,
      retry: false,
    }),
  },
  {
    test: /switched off|remote.*not (allowed|confirmed)|REMOTE_NOT/i,
    pipelines: ASK_AI,
    help: () => ({
      reason: 'Frames may not be sent to this model server: it is remote, and remote servers are off or not yet confirmed.',
      advice: 'Choose a model server on this computer or network, or have an administrator allow this one.',
      fix: MODEL_SERVERS,
      retry: false,
    }),
  },
  {
    test: /model .*not found|not found.*model|pull the model|try pulling|no such model/i,
    pipelines: ASK_AI,
    help: () => ({
      reason: "The model isn't on the model server.",
      advice: 'Download it there (for Ollama: ollama pull <model>), or choose another model, then run it again.',
      fix: MODEL_SERVERS,
      retry: false,
    }),
  },
  {
    test: /connect|refused|unreachable|can't reach|cannot reach|timed? ?out|name or service|ollama/i,
    pipelines: ASK_AI,
    help: () => ({
      reason: "The model server didn't answer.",
      advice: 'Start it (for Ollama: ollama serve, or open the Ollama app) or check its address, then run it again.',
      fix: MODEL_SERVERS,
      retry: false,
    }),
  },
  {
    test: /hugging ?face|HF_TOKEN|gated|access token|accept the (user )?conditions/i,
    help: () => ({
      reason: 'The model needs a Hugging Face token, with its terms accepted.',
      advice: 'Add the token in Settings, accept the model’s terms on Hugging Face, then run it again.',
      fix: CONNECTION,
      retry: false,
    }),
  },
  {
    test: /out of memory|CUDA error|cudnn|\bOOM\b/i,
    help: () => ({
      reason: 'The graphics card ran out of memory, or failed.',
      advice: 'Close other programs using the GPU, or run fewer pipelines at once, then run it again.',
      retry: true,
    }),
  },
  {
    test: /no audio|audio track|format not recognised|could not open audio|ffmpeg/i,
    help: () => ({
      reason: "This video has no sound the pipeline could read.",
      advice: "Running it again won't help; leave this pipeline out for this video.",
      retry: false,
    }),
  },
  {
    test: /not installed|not available|no module named|requires? (the )?extras?|install/i,
    help: () => ({
      reason: "The pipeline isn't fully installed on the server.",
      advice: 'Install it on the Pipelines page (an administrator can), then run it again.',
      fix: PIPELINES,
      retry: false,
    }),
  },
  {
    test: /No result was recorded/i,
    help: () => ({
      reason: 'The run finished but this step saved no result.',
      advice: 'Run it again; if it happens again, report a problem.',
      retry: true,
    }),
  },
];

export function explainFailure(pipeline: string, error: string | null | undefined): FailureHelp {
  const text = error?.trim() ?? '';
  for (const rule of RULES) {
    if (rule.pipelines && !rule.pipelines.has(pipeline)) continue;
    if (rule.test.test(text)) return rule.help(text);
  }
  return {
    reason: text || 'It failed without saying why.',
    advice: 'Run it again. If it fails again, report a problem with this message (Details).',
    retry: true,
  };
}
