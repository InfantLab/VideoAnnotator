import { useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { AlertTriangle, ArrowRight, RotateCcw } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { explainFailure, type FailureHelp } from '@/lib/failureHelp';
import { notify } from '@/lib/notify';
import { runState } from '@/lib/runTarget';
import { videosWord } from '@/lib/runs';
import { userMessage } from '@/lib/userMessage';
import { runSettingsOf } from '@/lib/workflows';
import type { VideoItem } from '@/types/videos';

interface Problem {
  pipeline: string;
  help: FailureHelp;
  videos: string[];
  paths: string[];
  /** A job of this run that ran the pipeline: its settings are the ones to repeat. */
  jobId: string;
  /** The server's own words, for Details. */
  errors: string[];
}

/** This run's failures, one entry per pipeline and kind of failure. */
function runProblems(runId: string, videos: VideoItem[]): Problem[] {
  const byKey = new Map<string, Problem>();
  for (const video of videos) {
    for (const [pipeline, result] of Object.entries(video.results)) {
      if (result.state !== 'failed' || result.run_id !== runId) continue;
      const help = explainFailure(pipeline, result.error);
      const key = `${pipeline}\n${help.reason}`;
      const problem = byKey.get(key) ?? { pipeline, help, videos: [], paths: [], jobId: result.job_id, errors: [] };
      problem.videos.push(video.name);
      problem.paths.push(video.path);
      if (result.error && !problem.errors.includes(result.error)) problem.errors.push(result.error);
      byKey.set(key, problem);
    }
  }
  return [...byKey.values()];
}

/**
 * What failed in this run, why, and what to do: on the page, not behind a
 * hover (UAT #81), with a link to where it's fixed (UAT #82).
 */
export function RunProblems({ runId, videos, nameOf }: { runId: string; videos: VideoItem[]; nameOf: (pipeline: string) => string }) {
  const navigate = useNavigate();
  const [opening, setOpening] = useState<string | null>(null);
  const problems = runProblems(runId, videos);
  if (!problems.length) return null;

  // Just this pipeline on just these videos, with the run's own settings: the
  // rest of the run already worked (a retry would rerun everything).
  const runAgain = async (p: Problem) => {
    setOpening(p.pipeline);
    try {
      const { config } = await runSettingsOf(p.jobId);
      navigate('/run', {
        state: runState({
          target: { kind: 'videos', paths: p.paths, label: p.videos.length === 1 ? p.videos[0] : videosWord(p.videos.length) },
          settings: { selectedPipelines: [p.pipeline], config, label: 'this run’s settings' },
        }),
      });
    } catch (error) {
      notify({ title: "Couldn't open New run", body: userMessage(error), tone: 'error' });
    } finally {
      setOpening(null);
    }
  };
  return (
    <section className="space-y-2 rounded-md border border-destructive/40 bg-destructive/5 p-3 text-sm" aria-label="What failed" data-testid="run-problems">
      <h2 className="flex items-center gap-2 font-semibold">
        <AlertTriangle className="h-4 w-4 text-destructive" aria-hidden="true" />
        What failed
      </h2>
      <ul className="space-y-3">
        {problems.map((p) => (
          <li key={`${p.pipeline}-${p.help.reason}`} className="space-y-1" data-testid="run-problem">
            <p>
              <span className="font-medium">{nameOf(p.pipeline)}</span> failed on {videosWord(p.videos.length)}
              {p.videos.length <= 3 && <span className="text-muted-foreground"> ({p.videos.join(', ')})</span>}: {p.help.reason}
            </p>
            <p className="text-muted-foreground">{p.help.advice}</p>
            <div className="flex flex-wrap items-center gap-3">
              {p.help.fix && (
                <Link to={p.help.fix.to} className="inline-flex items-center gap-1 font-medium text-primary hover:underline">
                  {p.help.fix.label} <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
                </Link>
              )}
              {(p.help.retry || p.help.fix) && (
                <Button variant="outline" size="sm" className="h-7" disabled={opening !== null} onClick={() => void runAgain(p)}>
                  <RotateCcw className="mr-1 h-3.5 w-3.5" aria-hidden="true" />
                  Run {nameOf(p.pipeline)} again on {p.videos.length === 1 ? 'this video' : `these ${p.videos.length} videos`}…
                </Button>
              )}
              {p.errors.length > 0 && (
                <details className="text-xs text-muted-foreground">
                  <summary className="cursor-pointer">Details</summary>
                  <ul className="mt-1 space-y-1 font-mono">
                    {p.errors.slice(0, 5).map((e) => (
                      <li key={e} className="break-words">
                        {e}
                      </li>
                    ))}
                  </ul>
                </details>
              )}
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
