import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { useLocation, useNavigate } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';

import { apiClient } from '@/api/client';
import { APIError } from '@/api/handleError';
import { NeedsServer } from '@/components/NeedsServer';
import { PageHelp } from '@/components/PageHelp';
import { ChooseVideos, type Chosen } from '@/components/run/ChooseVideos';
import { StartRun } from '@/components/run/StartRun';
import { uploadRun } from '@/components/run/uploadRun';
import { runName, runSubject } from '@/lib/runName';
import { WhatToFind } from '@/components/run/WhatToFind';
import { WorkflowPicker } from '@/components/workflows/WorkflowPicker';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { usePipelineCatalog } from '@/hooks/usePipelineCatalog';
import { useRunSettings } from '@/hooks/useRunSettings';
import { useYourDefaults } from '@/hooks/useYourDefaults';
import { notify } from '@/lib/notify';
import { configFor, withDefaults, withYours } from '@/lib/pipelineDefaults';
import { isPipelineSelectable, partitionSelection } from '@/lib/pipelineExtras';
import { projectOf, runStartOf, type RunTarget } from '@/lib/runTarget';
import { videosWord } from '@/lib/runs';
import { rememberRunSetup, weightsNotesFor } from '@/lib/runSetup';
import { userMessage } from '@/lib/userMessage';
import { hrefOf } from '@/lib/videosScope';
import type { RunSettings } from '@/types/videos';
import { formatDay } from '@/lib/when';

const fileName = (path: string) => path.split(/[\\/]/).pop() ?? path;
const day = (iso: string | null | undefined) => formatDay(iso) || null;

interface Settings {
  key: string;
  selected: string[];
  config: Record<string, unknown>;
  source: ReactNode;
  /** Settings that came with a run being repeated are kept as they were, without your defaults. */
  exact?: boolean;
}

/** The server's prefill, said in words (spec 029 FR-012). */
function fromServer(found: RunSettings): Settings {
  const { source } = found;
  const when = day(source.changed_at);
  const words =
    source.kind === 'workflow'
      ? `the workflow “${source.name}”`
      : source.kind === 'project'
        ? `this project's settings${when ? `, last changed ${when}` : ''}`
        : source.kind === 'last_used'
          ? `your last run${source.name ? ` (${source.name})` : ''}${when ? `, ${when}` : ''}`
          : 'the defaults (nothing ticked until you choose)';
  return {
    key: `server:${source.kind}:${source.id ?? ''}:${source.changed_at ?? ''}`,
    selected: found.selected_pipelines,
    config: found.config,
    source: words,
  };
}

/** The videos of a folder or project target, asked of the server; others are known already. */
function useTargetVideos(target: RunTarget | null) {
  const query =
    target?.kind === 'project' ? { project: target.id } : target?.kind === 'folder' ? { folder: target.path, recursive: target.recursive } : null;
  return useQuery({
    queryKey: ['videos', 'run-target', query],
    queryFn: () => apiClient.listVideos(query!),
    enabled: query !== null,
    select: (data) => data.videos.filter((v) => v.available).map((v) => v.path),
    retry: false,
  });
}

/** A run being repeated: its own settings, to start from. */
function useRerunSettings(target: RunTarget | null) {
  return useQuery({
    queryKey: ['run-settings-of', target?.kind === 'rerun' ? target.runId : null],
    enabled: target?.kind === 'rerun',
    retry: false,
    queryFn: async () => {
      const rerun = target as Extract<RunTarget, { kind: 'rerun' }>;
      const job = rerun.single ? await apiClient.getJob(rerun.runId) : (await apiClient.getJobs(1, 1, { batchId: rerun.runId })).jobs[0];
      return { selected: job?.selected_pipelines ?? [], config: (job?.config ?? {}) as Record<string, unknown> };
    },
  });
}

/**
 * New run (spec 029 R9): opened on a target, two parts, What to find and
 * Start; pressing Start is the only confirmation (FR-017). Without a target,
 * it first asks for the videos.
 */
export default function NewRun() {
  const location = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [start] = useState(() => runStartOf(location.state));
  const [target, setTarget] = useState<RunTarget | null>(start.target);
  const [files, setFiles] = useState<File[] | null>(null);
  const [workflowId, setWorkflowId] = useState<string | null>(start.workflowId ?? null);
  const [selected, setSelected] = useState<string[]>([]);
  const [config, setConfig] = useState<Record<string, unknown>>({});
  const [applied, setApplied] = useState<string | null>(null);
  const [notices, setNotices] = useState<string[]>([]);
  const [valid, setValid] = useState(true);
  const [name, setName] = useState('');
  const [starting, setStarting] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [fromLastRun, setFromLastRun] = useState(false);

  const catalog = usePipelineCatalog();
  const pipelines = useMemo(() => catalog.data?.catalog.pipelines ?? [], [catalog.data]);
  const chosen = target !== null || files !== null;
  const own = start.settings && !workflowId ? start.settings : null;
  const rerunSettings = useRerunSettings(own ? null : target);
  const usesServer = !own && !(target?.kind === 'rerun' && !workflowId);
  const server = useRunSettings({ project: projectOf(target), workflow: workflowId }, chosen && usesServer);
  const targetVideos = useTargetVideos(target);
  const yours = useYourDefaults(chosen);
  const [yoursFilled, setYoursFilled] = useState<string[]>([]);

  const settings: Settings | null = useMemo(() => {
    if (own) {
      return {
        key: 'start',
        selected: own.selectedPipelines ?? [],
        config: own.config ?? {},
        source: own.label ?? 'the settings you came with',
        exact: true,
      };
    }
    if (target?.kind === 'rerun' && !workflowId) {
      return rerunSettings.data
        ? { key: `rerun:${target.runId}`, ...rerunSettings.data, source: `the run “${target.label}”`, exact: true }
        : null;
    }
    if (!server.data) return null;
    // A project with none of its own: the last run is offered, not applied (UAT #44, P6).
    const offer = server.data.last_run;
    if (!offer) return fromServer(server.data);
    const lastName = `your last run${offer.name ? `, ${offer.name}` : ''}`;
    const switchTo = (on: boolean, label: string) => (
      <Button variant="link" size="sm" className="h-auto p-0" onClick={() => setFromLastRun(on)} data-testid="settings-switch">
        {label}
      </Button>
    );
    return fromLastRun
      ? {
          key: `last-run:${offer.changed_at ?? ''}`,
          selected: offer.selected_pipelines,
          config: offer.config,
          source: (
            <>
              {lastName} · {switchTo(false, 'start from nothing instead')}
            </>
          ),
        }
      : {
          ...fromServer(server.data),
          source: (
            <>
              nothing yet: this project has no settings of its own · {switchTo(true, `start from ${lastName}`)}
            </>
          ),
        };
  }, [own, target, workflowId, rerunSettings.data, server.data, fromLastRun]);

  useEffect(() => {
    if (!settings || !pipelines.length || applied === settings.key || yours.isLoading) return;
    // Nothing ticked that the user, a project, a workflow or a last run didn't choose (UAT #42, P6).
    const wanted = settings.selected;
    const known = wanted.filter((id) => pipelines.some((p) => p.id === id));
    const { kept, leftOut } = partitionSelection(known, pipelines);
    const unknown = wanted.filter((id) => !known.includes(id)).map((id) => `${id}: not on this server`);
    setSelected(kept);
    setNotices([...leftOut, ...unknown]);
    // Your defaults fill only what the starting point leaves unset, and are said (UAT #71, P6).
    const filled = settings.exact ? { config: settings.config, filled: [] } : withYours(yours.data?.config ?? {}, settings.config);
    setConfig(withDefaults(pipelines, filled.config));
    setYoursFilled(filled.filled);
    setApplied(settings.key);
  }, [settings, pipelines, applied, yours.isLoading, yours.data]);

  // Until the starting settings are applied a tick would be overwritten by them.
  const settingsPending = settings
    ? pipelines.length > 0 && applied !== settings.key
    : server.isLoading || rerunSettings.isLoading;

  const onConfig = useCallback((updater: (prev: Record<string, unknown>) => Record<string, unknown>) => setConfig(updater), []);

  const paths = target?.kind === 'videos' ? target.paths : target?.kind === 'project' || target?.kind === 'folder' ? targetVideos.data ?? null : null;
  const count = files ? files.length : target?.kind === 'rerun' ? (target.single ? 1 : target.videoCount ?? null) : paths ? paths.length : null;
  const names = files ? files.map((f) => f.name) : paths ? paths.map(fileName) : [];
  const where = files
    ? 'from your computer, uploaded first'
    : target?.kind === 'folder'
      ? `in ${target.path}`
      : target?.kind === 'project'
        ? `in ${target.name}`
        : target?.kind === 'rerun'
          ? `of ${target.label}, used again`
          : 'on the server';
  const projectName = target?.kind === 'project' ? target.name : target?.kind === 'videos' ? target.projectName ?? null : null;
  // The name the run gets if none is typed; sent as it is, so the field's grey text is the truth (UAT #41).
  const defaultName =
    target?.kind === 'rerun' && !files
      ? `${target.label} (rerun)`
      : runName(
          runSubject(target, paths, files),
          selected.map((id) => pipelines.find((p) => p.id === id)?.name || id),
        );
  const blocked =
    selected.length === 0
      ? 'Choose at least one thing to find.'
      : pipelines.some((p) => selected.includes(p.id) && !isPipelineSelectable(p))
        ? "Some of the chosen pipelines can't run right now; take them out, or set them up on Pipelines."
        : !valid
          ? 'Fix the settings marked above first.'
          : null;

  const startRun = async () => {
    setStarting(true);
    setProblem(null);
    const runConfig = configFor(selected, config);
    try {
      let runId: string;
      let started: number;
      let skipped: string[] = [];
      if (files) {
        const result = await uploadRun(files, selected, runConfig, { name: name.trim() || defaultName, projectId: projectOf(target) });
        if (!result.created.length) throw new Error(result.failed.map((f) => `${f.name}: ${f.reason}`).join('; '));
        runId = result.runId;
        started = result.created.length;
        skipped = result.failed.map((f) => `${f.name}: ${f.reason}`);
      } else if (target?.kind === 'rerun') {
        const overrides = { selected_pipelines: selected, config: runConfig ?? {}, name: name.trim() || defaultName };
        if (target.single) {
          runId = (await apiClient.rerunJob(target.runId, overrides)).id;
          started = 1;
        } else {
          const result = await apiClient.rerunBatch(target.runId, overrides);
          runId = result.batch_id;
          started = result.created.length;
          skipped = result.skipped.map((s) => s.reason);
        }
      } else {
        const result = await apiClient.runVideos({
          paths: paths ?? [],
          selected_pipelines: selected,
          config: runConfig,
          name: name.trim() || defaultName,
          project_id: projectOf(target),
        });
        runId = result.run_id;
        started = result.created.length;
        skipped = result.skipped.map((s) => `${fileName(s.path)}: ${s.reason}`);
      }
      rememberRunSetup(runId, weightsNotesFor(pipelines, selected));
      queryClient.invalidateQueries({ queryKey: ['videos'] });
      notify({
        title: `Run started on ${videosWord(started)}`,
        body: `You can close this tab; results will be here.${skipped.length ? ` Not run: ${skipped.join('; ')}` : ''}`,
        action: { label: 'Show run', to: hrefOf({ run: runId }) },
        tone: 'success',
      });
      navigate(hrefOf({ run: runId }));
    } catch (error) {
      setProblem(error instanceof APIError || error instanceof Error ? userMessage(error) : String(error));
    } finally {
      setStarting(false);
    }
  };

  const choose = (choice: Chosen) => {
    if ('files' in choice) setFiles(choice.files);
    else setTarget(choice.target);
  };

  if (catalog.error instanceof APIError && catalog.error.status === 0) {
    return (
      <div className="container mx-auto max-w-3xl space-y-4 px-6 py-8">
        <NeedsServer what="A run finds things in videos on a VideoAnnotator server: speech, faces, people, scenes, and answers to your questions." />
      </div>
    );
  }

  return (
    <div className="container mx-auto max-w-5xl space-y-6 px-6 py-8">
      <div className="space-y-2">
        <Button variant="ghost" size="sm" onClick={() => (window.history.length > 1 ? navigate(-1) : navigate('/videos'))}>
          <ArrowLeft className="mr-2 h-4 w-4" />
          Back
        </Button>
        <h1 className="text-3xl font-bold">New run</h1>
        <PageHelp page="newRun">Choose what to find in some videos, then start.</PageHelp>
      </div>

      {chosen && (
        <p className="flex items-baseline gap-x-3 text-sm" data-testid="run-videos">
          <span className="text-muted-foreground">Videos</span>
          <span className="min-w-0 truncate">
            {count === null ? 'Counting…' : videosWord(count)} {where}
            {names.length > 0 && (
              <span className="text-muted-foreground" title={names.join('\n')}>
                : {names.slice(0, 2).join(', ')}
                {names.length > 2 && ` +${names.length - 2}`}
              </span>
            )}
          </span>
          <Button
            variant="link"
            size="sm"
            className="h-auto p-0"
            onClick={() => {
              setTarget(null);
              setFiles(null);
            }}
          >
            Change
          </Button>
        </p>
      )}

      {!chosen && (
        <Card>
          <CardHeader>
            <CardTitle>Which videos</CardTitle>
          </CardHeader>
          <CardContent>
            <ChooseVideos onChoose={choose} />
          </CardContent>
        </Card>
      )}

      {chosen && (
        <>
          <Card>
            <CardHeader>
              <CardTitle>What to find</CardTitle>
            </CardHeader>
            <CardContent>
              <WhatToFind
                pipelines={pipelines}
                isLoading={catalog.isLoading || settingsPending}
                error={catalog.error}
                restartRequired={catalog.data?.restartRequired ?? false}
                selected={selected}
                onSelect={setSelected}
                config={config}
                onConfig={onConfig}
                source={
                  settings ? (
                    <>
                      {settings.source}
                      {selected.some((id) => yoursFilled.includes(id)) && (
                        <span className="text-muted-foreground" data-testid="your-defaults-used">
                          {' '}
                          · with your defaults for{' '}
                          {selected
                            .filter((id) => yoursFilled.includes(id))
                            .map((id) => pipelines.find((p) => p.id === id)?.name || id)
                            .join(', ')}
                        </span>
                      )}
                    </>
                  ) : (
                    '…'
                  )
                }
                yours={yours.data?.config}
                workflows={<WorkflowPicker value={workflowId} onChange={setWorkflowId} />}
                notices={notices}
                onDismissNotices={() => setNotices([])}
                onValidity={setValid}
              />
            </CardContent>
          </Card>
          <Card>
            <CardHeader>
              <CardTitle>Start</CardTitle>
            </CardHeader>
            <CardContent>
              <StartRun
                count={count}
                pipelineTitles={selected.map((id) => pipelines.find((x) => x.id === id)?.name || id)}
                setupNotes={weightsNotesFor(pipelines, selected)}
                name={name}
                onName={setName}
                defaultName={defaultName}
                project={projectName}
                starting={starting}
                blocked={blocked}
                onStart={startRun}
              />
              {problem && (
                <p className="mt-3 text-sm text-destructive" role="alert">
                  {problem}
                </p>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
