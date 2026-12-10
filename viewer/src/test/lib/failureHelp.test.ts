import { describe, expect, it } from 'vitest';

import { explainFailure } from '@/lib/failureHelp';

describe('explainFailure (UAT #81, #82)', () => {
  it('says a stopped server is not the video’s fault, and that running again works', () => {
    const help = explainFailure('face_analysis', 'The server stopped while this was running (a restart or a crash).');
    expect(help.reason).toMatch(/server stopped/);
    expect(help.retry).toBe(true);
    expect(help.fix).toBeUndefined();
  });

  it('sends an Ask AI that couldn’t reach its model server to Model servers, not to Ask AI', () => {
    const help = explainFailure('vlm_annotation', 'Cannot connect to Ollama at http://host.docker.internal:11434: Connection refused');
    expect(help.reason).toBe("The model server didn't answer.");
    expect(help.fix).toEqual({ label: 'Model servers', to: '/settings#ask' });
  });

  it('tells a missing model apart from an unreachable server', () => {
    expect(explainFailure('vlm_annotation', "model 'qwen3.5:9b' not found, try pulling it first").reason).toBe(
      "The model isn't on the model server.",
    );
  });

  it('says when running again won’t help', () => {
    const help = explainFailure('speaker_diarization', 'No audio track');
    expect(help.retry).toBe(false);
    expect(help.advice).toMatch(/won't help/);
  });

  it('keeps an unknown message as the reason', () => {
    expect(explainFailure('scene_detection', 'Something odd').reason).toBe('Something odd');
  });
});
