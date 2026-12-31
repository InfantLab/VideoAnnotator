import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { errorCode, userMessage } from '@/lib/userMessage';
import { PageHelp } from '@/components/PageHelp';
import { useQueries, useQuery, useQueryClient } from '@tanstack/react-query';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { AlertTriangle, Download, Film, Loader2 } from 'lucide-react';

import { PlayableCopyOffer } from '@/components/PlayableCopyOffer';
import { PlayerBar } from '@/components/video/PlayerBar';
import { apiClient } from '@/api/client';
import { APIError, isNeedsKey } from '@/api/handleError';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card } from '@/components/ui/card';
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@/components/ui/alert-dialog';
import { AnswerLane } from '@/components/lanes/AnswerLane';
import { LaneLabel } from '@/components/lanes/LaneLabel';
import { Playhead } from '@/components/lanes/Playhead';
import { SampleTicks } from '@/components/lanes/SampleTicks';
import { TimeAxis } from '@/components/lanes/TimeAxis';
import { AnswerShapeEditor } from '@/components/ask/AnswerShapeEditor';
import { AnswersTable, type AnswerColumn } from '@/components/ask/AnswersTable';
import { EndpointBadge } from '@/components/ask/EndpointBadge';
import { HistoryList, type HistoryFilters } from '@/components/ask/HistoryList';
import { QuestionPanel } from '@/components/ask/QuestionPanel';
import { RunControls, type RunState } from '@/components/ask/RunControls';
import { SamplingControls } from '@/components/ask/SamplingControls';
import { Tally } from '@/components/ask/Tally';
import { VideoPicker } from '@/components/ask/VideoPicker';
import { useServerCapabilitiesContext } from '@/contexts/ServerCapabilitiesContext';
import { useVlmModels } from '@/hooks/useVlmModels';
import { useRunAnswers } from '@/hooks/useRunAnswers';
import { entryLabel, entryTitle, framesSentNote, fullSampling, MAX_SHOWN, nearest, samplingSummary } from '@/lib/ask';
import { answerColours, colourOf, reasoningOf, valueWords } from '@/lib/answerColours';
import { parseApiError } from '@/lib/errorHandling';
import { estimate } from '@/lib/estimate';
import { saveBlob, zipBlobs } from '@/lib/exports';
import { formatClock, formatClockTenths } from '@/lib/lanes';
import { chooseMoments, clipSettings, MIN_STEP, samplePoints, samplingToConfig } from '@/lib/sampling';
import { askWizardStart } from '@/lib/wizardStart';
import { runState } from '@/lib/runTarget';
import { cleanShape, countedField, shapeProblem, withShapeSentence } from '@/lib/answerShape';
import type { ExampleQuestion } from '@/lib/askExamples';
import { Misfit } from '@/components/ask/Misfit';
import { KIND_SHORT, MODEL_SERVERS_QUERY_KEY } from '@/lib/modelServers';
import {
  DEFAULT_SAMPLING,
  DEFAULT_SERVER_ID,
  type AskAnswer,
  type AskEntry,
  type AskLibraryPrompt,
  type AskSampling,
  type AnswerShape,
  type ModelServer,
} from '@/types/ask';

const TRY_COUNT = 10;

/** The answer shown beside the video, and the try or run it came from. */
type Featured = { answer: AskAnswer; sampling: AskSampling; entry?: AskEntry };
const TRY_POLL_MS = 1000;
const FRAMES_DEBOUNCE_MS = 150;
const TOKEN_REFRESH_MS = 45 * 60 * 1000;

const nameOf = (path: string) => path.split(/[\\/]/).pop() || path;

function samplingFromParams(params: URLSearchParams): AskSampling {
  try {
    const raw = params.get('sampling');
    return raw ? fullSampling(JSON.parse(raw) as Partial<AskSampling>) : DEFAULT_SAMPLING;
  } catch {
    return DEFAULT_SAMPLING;
  }
}

function useDebounced<T>(value: T, ms: number): T {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setDebounced(value), ms);
    return () => clearTimeout(timer);
  }, [value, ms]);
  return debounced;
}

/** Frames shown beside the video: the ones a sample sends, from the server's own decoder. */
function FrameStrip({ path, t, sampling }: { path: string; t: number | null; sampling: AskSampling }) {
  const frames = sampling.frames ?? 1;
  const clip = clipSettings(sampling.clip);
  const { data, isFetching } = useQuery({
    queryKey: ['ask', 'frames', path, t, sampling.interval, frames, sampling.spacing, clip?.length, clip?.fps],
    queryFn: () =>
      apiClient.getFrames({ path, t: t ?? 0, interval: sampling.interval ?? 5, frames, spacing: sampling.spacing, clip }),
    enabled: t !== null && Boolean(path),
    staleTime: Infinity,
    retry: false,
  });
  if (t === null) return null;
  return (
    <div className="space-y-1" data-testid="frame-strip">
      <div className="flex gap-1 overflow-x-auto">
        {data?.frames.map((f) => (
          <figure key={f.frame_number} className="shrink-0">
            <img src={`data:image/jpeg;base64,${f.jpeg_base64}`} alt={`Frame ${f.frame_number}`} className="h-20 rounded border" />
            <figcaption className="text-center text-[10px] text-muted-foreground tabular-nums">
              {formatClockTenths(f.timestamp_sec)}
            </figcaption>
          </figure>
        ))}
        {isFetching && !data && <Loader2 className="h-4 w-4 animate-spin text-muted-foreground" />}
      </div>
      {data && data.frames.length < data.requested && (
        <p className="text-xs text-muted-foreground">
          {data.frames.length} of {data.requested} frames: the rest fall outside the video.
        </p>
      )}
    </div>
  );
}

/** The server's plain "start it" hint, which the message already says; its container hint is worth showing. */
const GENERIC_START_HINT = /^Start it with 'ollama serve'\.?$/;

/** What's missing when there's no model to ask, in words (US1 scenario 4). */
function NoModel({ unreachable, detail, server }: { unreachable: boolean; detail?: string; server?: ModelServer }) {
  if (server && server.id !== DEFAULT_SERVER_ID) {
    return (
      <Alert data-testid="no-model">
        <AlertTriangle className="h-4 w-4" />
        <AlertTitle>{unreachable ? `Ask AI can't reach ${server.name}` : `No models on ${server.name}`}</AlertTitle>
        <AlertDescription className="space-y-1 text-sm">
          {unreachable ? (
            <p>
              Check the {KIND_SHORT[server.kind]} server at <code>{server.base_url}</code> is running and that this
              VideoAnnotator server can reach it, or choose another model server.{detail ? ` ${detail}` : ''}
            </p>
          ) : (
            <p>
              {server.name} is running but lists no models. Load a vision model in it, then reload this page.
            </p>
          )}
          <p>
            <Link className="underline" to="/settings">
              Settings → Model servers
            </Link>{' '}
            checks a server and says what's wrong.
          </p>
        </AlertDescription>
      </Alert>
    );
  }
  return (
    <Alert data-testid="no-model">
      <AlertTriangle className="h-4 w-4" />
      <AlertTitle>{unreachable ? "Ollama isn't running" : 'No model to ask yet'}</AlertTitle>
      <AlertDescription className="space-y-2 text-sm">
        {unreachable ? (
          <>
            <p>
              Ask AI sends frames to a vision model in Ollama. If Ollama is installed, start it: open the Ollama app,
              or run <code>ollama serve</code> in a terminal. This page notices when it's running.
            </p>
            <p>
              Not installed yet? Get it from{' '}
              <a className="underline" href="https://ollama.com/download" target="_blank" rel="noreferrer">
                ollama.com/download
              </a>
              .
            </p>
            {detail && !GENERIC_START_HINT.test(detail) && (
              <p className="text-xs text-muted-foreground">{detail}</p>
            )}
          </>
        ) : (
          <p>
            Ollama is running but has no model. Get one with <code>ollama pull qwen3.5:9b</code> (or any vision
            model). This page notices when it's there.
          </p>
        )}
        <p>
          The <Link className="underline" to="/pipelines">Pipelines</Link> page shows what's ready.
        </p>
      </AlertDescription>
    </Alert>
  );
}

/**
 * Ask AI (spec 027): a question about a video, tried on a frame or a few,
 * kept in a history shared on the server, then run on the whole video with
 * answers arriving as they come.
 */
/** The answer as it is coloured: by its first field that can be counted, not a description. */
function byCounted<A extends Pick<AskAnswer, 'label' | 'fields'>>(answer: A, shape: AnswerShape | null): A {
  const name = countedField(shape);
  return name && answer.fields && name in answer.fields ? { ...answer, fields: { [name]: answer.fields[name] } } : answer;
}
const LEGEND_SHOWN = 16;

const AskAI = () => {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const { capabilities, error: serverError, isLoading: connecting } = useServerCapabilitiesContext();

  const videoPath = params.get('video') ?? '';
  const entryParam = params.get('entry');

  const [question, setQuestion] = useState(() => params.get('prompt') ?? '');
  const [model, setModel] = useState(() => params.get('model') ?? '');
  const [sampling, setSampling] = useState<AskSampling>(() => samplingFromParams(params));
  const [answerShape, setAnswerShape] = useState<AnswerShape | null>(null);
  // Forcing the shape through the server's structured output: an explicit choice, off by default (D5).
  const [enforceShape, setEnforceShape] = useState(false);
  /** Fields writes its sentence into the question, visibly (D5). */
  const changeShape = (next: AnswerShape | null) => {
    setQuestion((q) => withShapeSentence(q, answerShape, next));
    setAnswerShape(next);
  };
  /** An example brings its own fields: the last question's would be checked against it. */
  const insertExample = (example: ExampleQuestion) => {
    const shape = example.shape ?? null;
    setQuestion(withShapeSentence(example.text, null, shape));
    setAnswerShape(shape);
  };
  const [samplingKey, setSamplingKey] = useState(0);
  const [restoredId, setRestoredId] = useState<string | null>(null);
  const [shown, setShown] = useState<string[]>([]);
  const [time, setTime] = useState(0);
  const [mediaDuration, setMediaDuration] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  // Its playable copy instead of the original (viewer design D7).
  const [useCopy, setUseCopy] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [cantPlay, setCantPlay] = useState(false);
  const [filters, setFilters] = useState<HistoryFilters>({ thisVideo: true, mine: false });
  const [pendingSend, setPendingSend] = useState<null | (() => Promise<void>)>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [hovered, setHovered] = useState<Featured | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [pressed, setPressed] = useState<'here' | 'moments' | null>(null);
  const videoRef = useRef<HTMLVideoElement>(null);

  const [serverId, setServerId] = useState<string | null>(() => params.get('server'));
  const serversQuery = useQuery({
    queryKey: MODEL_SERVERS_QUERY_KEY,
    queryFn: () => apiClient.listModelServers(),
    enabled: Boolean(capabilities),
    retry: false,
  });
  const askSettings = useQuery({
    queryKey: ['ask', 'settings'],
    queryFn: () => apiClient.getAskSettings(),
    enabled: Boolean(capabilities) && serverId === null,
    retry: false,
  });
  useEffect(() => {
    if (serverId === null && (askSettings.data || askSettings.isError)) {
      setServerId(askSettings.data?.server ?? DEFAULT_SERVER_ID);
    }
  }, [serverId, askSettings.data, askSettings.isError]);
  const servers = useMemo(() => serversQuery.data?.servers ?? [], [serversQuery.data]);
  const server = servers.find((s) => s.id === serverId) ?? servers.find((s) => s.id === DEFAULT_SERVER_ID);
  const backend = server?.kind ?? 'ollama';

  const models = useVlmModels({ enabled: Boolean(capabilities), server: server?.id, pollWhileMissing: true });
  const endpointQuery = useQuery({
    queryKey: ['ask', 'endpoint', server?.base_url ?? ''],
    queryFn: () => apiClient.getEndpoint(server?.base_url),
    enabled: Boolean(capabilities),
    retry: false,
  });
  const endpoint = models.data?.endpoint ?? endpointQuery.data;

  // Spec 033 FR-027: a short clip only where the model takes video, asked once
  // with a synthetic clip when nobody has checked yet.
  const knownVideo = server?.video_models?.[model];
  const videoProbe = useQuery({
    queryKey: ['ask', 'video-probe', server?.id, model],
    queryFn: async () => {
      const result = await apiClient.checkModelServer({
        kind: 'openai_compatible',
        base_url: server!.base_url,
        id: server!.id,
        model,
      });
      void queryClient.invalidateQueries({ queryKey: MODEL_SERVERS_QUERY_KEY });
      return result.video ?? null;
    },
    enabled: Boolean(
      server &&
        backend !== 'ollama' &&
        knownVideo === undefined &&
        endpoint?.class === 'local' &&
        models.data?.server === server.id &&
        models.data.models.includes(model),
    ),
    staleTime: Infinity,
    retry: false,
  });
  const takesVideo = knownVideo ?? videoProbe.data ?? undefined;
  const video =
    backend === 'ollama'
      ? { offered: false, reason: "Ollama can't take video" }
      : takesVideo
        ? { offered: true }
        : {
            offered: false,
            reason: videoProbe.isFetching ? 'checking whether this model takes video…' : "this model or server doesn't take video",
          };
  useEffect(() => {
    if (sampling.clip && !video.offered && !videoProbe.isFetching) setSampling((prev) => ({ ...prev, clip: null }));
  }, [sampling.clip, video.offered, videoProbe.isFetching]);

  const chooseServer = (id: string) => {
    if (id === server?.id) return;
    setServerId(id);
    setModel('');
    void apiClient.setAskSettings({ server: id }).catch(() => undefined);
  };

  // A model from another server can't be asked here: a server's first list
  // replaces it (spec 033); otherwise only an empty choice is filled.
  const listedFor = useRef<string | undefined>(undefined);
  useEffect(() => {
    const data = models.data;
    if (!data?.models.length) return;
    const fresh = listedFor.current !== data.server;
    listedFor.current = data.server;
    if (!model || (fresh && listedFor.current !== undefined && !data.models.includes(model))) setModel(data.models[0]);
  }, [model, models.data]);

  const stream = useQuery({
    queryKey: ['ask', 'stream', videoPath],
    queryFn: () => apiClient.streamToken(videoPath),
    enabled: Boolean(videoPath && capabilities),
    refetchInterval: TOKEN_REFRESH_MS,
    retry: false,
  });
  const duration = stream.data?.duration_sec || mediaDuration;

  const history = useQuery({
    queryKey: ['ask', 'entries', filters.thisVideo ? videoPath : '', filters.mine],
    queryFn: () => apiClient.listEntries({ videoPath: filters.thisVideo ? videoPath : undefined, mine: filters.mine }),
    enabled: Boolean(capabilities),
    retry: false,
  });
  const thisVideoHistory = useQuery({
    queryKey: ['ask', 'entries', videoPath, false],
    queryFn: () => apiClient.listEntries({ videoPath }),
    enabled: Boolean(capabilities && videoPath),
    retry: false,
  });

  const shownQueries = useQueries({
    queries: shown.map((id) => ({
      queryKey: ['ask', 'entry', id],
      queryFn: () => apiClient.getEntry(id),
      refetchInterval: (query: { state: { data?: AskEntry } }) =>
        query.state.data?.status === 'running' ? TRY_POLL_MS : false,
      retry: false,
    })),
  });
  const shownEntries = shownQueries.map((q) => q.data).filter((e): e is AskEntry => Boolean(e));
  const runJobs = shownEntries.filter((e) => e.kind === 'run' && e.job_id).map((e) => e.job_id as string);
  const runAnswers = useRunAnswers(runJobs);

  // A finished try or run belongs in the history list as finished.
  const settled = shownEntries.filter((e) => e.status !== 'running').map((e) => e.id).join(',');
  useEffect(() => {
    if (settled) void queryClient.invalidateQueries({ queryKey: ['ask', 'entries'] });
  }, [settled, queryClient]);

  useEffect(() => {
    setShown([]);
    setSelectedId(null);
    setCantPlay(false);
    setUseCopy(false);
    setMediaDuration(0);
  }, [videoPath]);

  const points = useMemo(() => {
    // Half-typed settings draw no ticks: samplePoints throws on what it can't sample.
    if (![duration, sampling.interval, sampling.start ?? 0].every(Number.isFinite)) return [];
    if (!(duration > 0) || !((sampling.interval ?? 0) >= MIN_STEP) || (sampling.start ?? 0) < 0) return [];
    return samplePoints(duration, sampling.interval ?? 5, sampling.start ?? 0, sampling.end ?? null, sampling.moments ?? null);
  }, [duration, sampling]);
  const tryMoments = useMemo(() => chooseMoments(points, TRY_COUNT), [points]);
  const allHistory = useMemo(() => thisVideoHistory.data?.entries ?? [], [thisVideoHistory.data]);
  const runEstimate = estimate(points.length, sampling.frames ?? 1, model, allHistory);

  const answersOf = useCallback(
    (entry: AskEntry): AskAnswer[] =>
      entry.kind === 'run' && entry.job_id ? runAnswers[entry.job_id]?.answers ?? [] : entry.answers ?? [],
    [runAnswers],
  );
  const shapeOf = (entry: AskEntry) => (entry.answer_shape as unknown as AnswerShape | null | undefined) ?? null;
  // One colour per answer, kept across every try and run of a question (UAT #23).
  const colours = useMemo(() => {
    const byQuestion = new Map<string, AskAnswer[]>();
    for (const entry of shownEntries) byQuestion.set(entry.prompt, [
        ...(byQuestion.get(entry.prompt) ?? []),
        ...answersOf(entry).map((a) => byCounted(a, shapeOf(entry))),
      ]);
    return new Map([...byQuestion].map(([prompt, answers]) => [prompt, answerColours(prompt, answers)]));
  }, [shownEntries, answersOf]);
  const colourFor = (entry: AskEntry) => (answer: Pick<AskAnswer, 'label' | 'fields'>) =>
    colours.get(entry.prompt)?.colour(byCounted(answer, shapeOf(entry))) ?? colourOf(undefined);
  const columns: AnswerColumn[] = shownEntries.map((entry) => ({
    key: entry.id,
    title: entryLabel(entry),
    subtitle: `${entryTitle(entry)} · ${samplingSummary(entry.sampling)}`,
    answers: answersOf(entry),
    frames: entry.sampling.frames ?? 1,
    colour: colourFor(entry),
    shape: shapeOf(entry),
  }));
  const shownAnswers = columns.flatMap((c) => c.answers);
  // The tally counts one try or run at a time, never a frame try into a run (UAT #50).
  const [tallyId, setTallyId] = useState<string | null>(null);
  const tallyEntry =
    shownEntries.find((e) => e.id === tallyId) ?? shownEntries.find((e) => e.kind === 'run') ?? shownEntries[0];
  const nearestSample = nearest(points, time);
  const nearestAnswer = nearest(
    shownAnswers.map((a) => a.t),
    time,
  );
  const debouncedSample = useDebounced(nearestSample, FRAMES_DEBOUNCE_MS);

  const latestRun = shownEntries.find((e) => e.kind === 'run' && e.job_id);
  const latestRunState = latestRun?.job_id ? runAnswers[latestRun.job_id] : undefined;
  const run: RunState | null = latestRun
    ? {
        status: (latestRunState?.status ?? latestRun.status) as RunState['status'],
        planned: latestRunState?.planned ?? 0,
        done: latestRunState?.done ?? 0,
      }
    : null;
  const runningTry = shownEntries.find((e) => e.kind === 'try' && e.status === 'running');
  const anyTryRunning = Boolean(runningTry);
  const trying = runningTry ? ((runningTry.moments?.length ?? 1) > 1 ? 'moments' : 'here') : pressed;

  // The answer card follows the player: the answer nearest its moment, of the try or run last chosen if several tie.
  const atPlayhead = (() => {
    let best: Featured | null = null;
    let bestScore = Infinity;
    for (const entry of shownEntries) {
      const answers = answersOf(entry);
      const t = nearest(answers.map((a) => a.t), time);
      const answer = answers.find((a) => a.t === t);
      if (t === null || !answer) continue;
      const score = Math.abs(t - time) - (entry.id === selectedId ? 1e-3 : 0);
      if (score < bestScore) {
        best = { answer, sampling: fullSampling(entry.sampling), entry };
        bestScore = score;
      }
    }
    return best;
  })() as Featured | null;
  const featured = hovered ?? atPlayhead;
  // A try on several moments: which one the card shows, so the rest aren't missed.
  const featuredOf = (() => {
    const entry = featured?.entry;
    if (!featured || !entry) return null;
    const answers = answersOf(entry);
    const index = answers.findIndex((a) => Math.abs(a.t - featured.answer.t) < 1e-6);
    return index < 0 ? null : { entry, answers, index };
  })();

  const seek = (t: number) => {
    const clamped = Math.max(0, duration > 0 ? Math.min(t, duration) : t);
    setTime(clamped);
    if (videoRef.current) videoRef.current.currentTime = clamped;
  };
  const playPause = () => {
    const v = videoRef.current;
    if (!v) return;
    if (v.paused) void v.play().catch(() => {});
    else v.pause();
  };
  /** ⏮ ⏭ step through the sampled moments: what the model is asked about (UAT #20). */
  const stepSample = (direction: -1 | 1) => {
    const EPS = 0.05;
    const next = direction > 0 ? points.find((p) => p > time + EPS) : [...points].reverse().find((p) => p < time - EPS);
    if (next !== undefined) seek(next);
  };

  const select = (entry: AskEntry, answer: AskAnswer) => {
    setSelectedId(entry.id);
    seek(answer.t);
  };

  /** Remove a question from the earlier ones; one a run used stays with the run, hidden here (UAT #65). */
  const forgetQuestion = async (prompt: AskLibraryPrompt) => {
    try {
      await apiClient.deletePrompt(prompt.sha256);
    } catch (e) {
      if (errorCode(e) !== 'PROMPT_USED_BY_JOBS') {
        setNotice(`Couldn't delete that question: ${userMessage(e)}`);
        return;
      }
      await apiClient.updatePrompt(prompt.sha256, { hidden: true });
      setNotice('A run used that question, so it stays with the run; it no longer shows here.');
    }
    await queryClient.invalidateQueries({ queryKey: ['ask', 'entries'] });
  };

  const show = (id: string) => setShown((prev) => [id, ...prev.filter((x) => x !== id)].slice(0, MAX_SHOWN));

  /** Sends nothing to a remote model server until someone has agreed to it (FR-015). */
  const send = (action: () => Promise<void>) => {
    if (endpoint && endpoint.class === 'remote' && !endpoint.confirmed) setPendingSend(() => action);
    else void action();
  };

  const asked = async (make: () => Promise<AskEntry>) => {
    setNotice(null);
    setBusy(true);
    try {
      const entry = await make();
      queryClient.setQueryData(['ask', 'entry', entry.id], entry);
      show(entry.id);
      setRestoredId(entry.id);
      void queryClient.invalidateQueries({ queryKey: ['ask', 'entries'] });
    } catch (e) {
      if (e instanceof APIError && e.status === 409) {
        void queryClient.invalidateQueries({ queryKey: ['ask', 'endpoint'] });
        void queryClient.invalidateQueries({ queryKey: ['videoannotator', 'vlm', 'models'] });
        setPendingSend(() => () => asked(make));
      } else {
        setNotice(userMessage(e));
      }
    } finally {
      setBusy(false);
    }
  };

  const cantEnforce = server && server.structured_output === false ? server.name : null;
  const request = {
    video_path: videoPath,
    prompt: question,
    model,
    base_url: server?.base_url ?? endpoint?.baseUrl ?? null,
    backend,
    answer_shape: answerShape ? (cleanShape(answerShape) as unknown as Record<string, unknown>[]) : null,
    enforce_shape: Boolean(answerShape) && enforceShape && !cantEnforce,
    think: false,
    sampling,
  };
  const shapeInvalid = answerShape !== null && shapeProblem(answerShape) !== null;
  const tryHere = () => {
    setPressed('here');
    send(() => asked(() => apiClient.createTry({ ...request, at: Math.round(time * 1000) / 1000 })));
  };
  const tryMany = () => {
    setPressed('moments');
    send(() => asked(() => apiClient.createTry({ ...request, count: TRY_COUNT })));
  };
  const runWhole = () => send(() => asked(() => apiClient.createRun(request)));

  const stop = async () => {
    if (!latestRun?.job_id) return;
    try {
      await apiClient.cancelJob(latestRun.job_id);
    } catch (e) {
      setNotice(`Couldn't stop the run: ${userMessage(e)}`);
    }
  };

  // A run elsewhere says where it goes; the default keeps reading as before.
  const serverConfig = (): Record<string, unknown> =>
    backend === 'ollama' && server?.id === DEFAULT_SERVER_ID ? {} : { backend, base_url: server?.base_url };
  const config = () => ({
    ...samplingToConfig(sampling),
    ...serverConfig(),
    ...(answerShape ? { answer_shape: cleanShape(answerShape), ...(enforceShape && !cantEnforce ? { enforce_shape: true } : {}) } : {}),
  });
  const moreVideos = () => {
    const start = askWizardStart(question, model, config());
    navigate('/run', { state: runState({ target: null, settings: start.mode === 'settings' ? { ...start } : undefined }) });
  };
  const saveWorkflow = async () => {
    try {
      const preset = await apiClient.createPreset({
        name: `${entryTitle({ name: null, prompt: question })} (${model})`,
        selected_pipelines: ['vlm_annotation'],
        config: { vlm_annotation: { ...config(), prompt: question, model } },
      });
      setNotice(`Saved as workflow “${preset.name}”.`);
    } catch (e) {
      setNotice(`Couldn't save the workflow: ${userMessage(e)}`);
    }
  };

  const knownQuestions = useMemo(
    () =>
      new Set([
        ...(history.data?.entries ?? []).map((e) => e.prompt),
        ...(history.data?.library ?? []).map((p) => p.text),
        ...allHistory.map((e) => e.prompt),
      ]),
    [history.data, allHistory],
  );

  const restoreFields = useCallback(
    (entry: Pick<AskEntry, 'prompt' | 'model' | 'sampling'> & Partial<Pick<AskEntry, 'base_url' | 'backend'>>) => {
      setQuestion(entry.prompt);
      setModel(entry.model);
      setSampling(fullSampling(entry.sampling));
      setSamplingKey((k) => k + 1);
      setAnswerShape(((entry as Partial<AskEntry>).answer_shape as unknown as AnswerShape | null) ?? null);
      const same = entry.base_url ? servers.find((s) => s.base_url === entry.base_url.replace(/\/+$/, '')) : undefined;
      if (same) setServerId(same.id);
    },
    [servers],
  );

  /** A question typed but never tried is kept before another is put back (US2 scenario 2). */
  const keepDraft = async () => {
    if (!question.trim() || knownQuestions.has(question) || !videoPath || !model) return;
    try {
      await apiClient.createDraft({
        video_path: videoPath,
        prompt: question,
        model,
        base_url: request.base_url,
        backend,
        answer_shape: request.answer_shape,
        think: false,
        sampling,
      });
    } catch {
      // The restore still happens; the draft was a courtesy.
    }
  };

  const restore = async (entry: AskEntry) => {
    await keepDraft();
    restoreFields(entry);
    setRestoredId(entry.id);
    const next = new URLSearchParams(params);
    next.set('entry', entry.id);
    next.set('video', entry.video_path);
    setParams(next);
    if (entry.kind !== 'draft' && entry.video_path === videoPath) show(entry.id);
    void queryClient.invalidateQueries({ queryKey: ['ask', 'entries'] });
  };

  const restoreLibrary = async (prompt: AskLibraryPrompt) => {
    await keepDraft();
    setQuestion(prompt.text);
    setAnswerShape((prompt.answer_shape as unknown as AnswerShape | null) ?? null);
    if (prompt.models?.length) setModel(prompt.models[0]);
  };

  // Opened at /ask?entry=<id>: put that entry back once.
  useEffect(() => {
    if (!entryParam || entryParam === restoredId || !capabilities) return;
    let cancelled = false;
    void apiClient
      .getEntry(entryParam)
      .then((entry) => {
        if (cancelled) return;
        restoreFields(entry);
        setRestoredId(entry.id);
        if (entry.kind !== 'draft') setShown((prev) => (prev.includes(entry.id) ? prev : [entry.id, ...prev].slice(0, MAX_SHOWN)));
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [entryParam, restoredId, capabilities, restoreFields]);

  const exportShown = async () => {
    try {
      const files = await Promise.all(
        shownEntries.map(async (entry) => {
          const download = await apiClient.exportEntryTable(entry.id);
          return { name: download.filename ?? `${entryTitle(entry)}.csv`, blob: download.blob };
        }),
      );
      if (files.length === 1) saveBlob(files[0].blob, files[0].name);
      else if (files.length > 1) saveBlob(await zipBlobs(files), `${nameOf(videoPath)} answers.zip`);
    } catch (e) {
      setNotice(`Couldn't export the answers: ${userMessage(e)}`);
    }
  };

  const shapedShown = shownEntries.filter((entry) => entry.answer_shape);
  const exportWide = async () => {
    try {
      const files = await Promise.all(
        shapedShown.map(async (entry) => {
          const download = await apiClient.exportEntryWide(entry.id);
          return { name: download.filename ?? `${entryTitle(entry)} answers wide.csv`, blob: download.blob };
        }),
      );
      if (files.length === 1) saveBlob(files[0].blob, files[0].name);
      else if (files.length > 1) saveBlob(await zipBlobs(files), `${nameOf(videoPath)} answers by field.zip`);
    } catch (e) {
      setNotice(`Couldn't export the answers: ${userMessage(e)}`);
    }
  };

  if (!capabilities) {
    return (
      <div className="container mx-auto max-w-3xl p-6">
        <h1 className="mb-4 text-3xl font-bold">Ask AI</h1>
        {connecting ? (
          <p className="text-sm text-muted-foreground">Connecting to the server…</p>
        ) : (
          <Alert data-testid="needs-server">
            <AlertTriangle className="h-4 w-4" />
            <AlertTitle>Ask AI needs a VideoAnnotator server and a model</AlertTitle>
            <AlertDescription>
              The server reads your video and asks a vision model running beside it. Connect to a server in{' '}
              <Link className="underline" to="/settings">
                Settings
              </Link>
              , or start one on this computer (
              <a
                className="underline"
                href="https://github.com/InfantLab/VideoAnnotator/blob/master/docs/installation/INSTALLATION.md"
                target="_blank"
                rel="noreferrer"
              >
                how
              </a>
              ).{serverError ? ` (${userMessage(serverError)})` : ''}
            </AlertDescription>
          </Alert>
        )}
      </div>
    );
  }

  // Without a key the app's banner says so; the model server is fine (UAT #39).
  const noModels = (models.isError && !isNeedsKey(models.error)) || (models.data && models.data.models.length === 0);
  const unreachableDetail = models.error ? parseApiError(models.error).hint : undefined;

  return (
    <div className="container mx-auto max-w-[1600px] space-y-4 p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Ask AI</h1>
          <PageHelp page="ask">Ask a vision model about moments of a video; try it on a few, then run it on the whole video.</PageHelp>
          {videoPath && (
            <p className="flex items-center gap-1 text-sm text-muted-foreground" title={videoPath}>
              <Film className="h-4 w-4" /> {nameOf(videoPath)}
              <Button variant="link" size="sm" className="h-auto p-0 pl-2" onClick={() => setParams(new URLSearchParams())}>
                Choose another video
              </Button>
            </p>
          )}
        </div>
      </div>

      {noModels && <NoModel unreachable={models.isError} detail={unreachableDetail} server={server} />}
      {notice && (
        <Alert>
          <AlertDescription>{notice}</AlertDescription>
        </Alert>
      )}

      {!videoPath ? (
        <VideoPicker
          onChoose={(path) => {
            const next = new URLSearchParams(params);
            next.set('video', path);
            setParams(next);
          }}
        />
      ) : (
        <>
          <div className="grid gap-4 items-start lg:grid-cols-[minmax(340px,400px)_1fr]">
            <Card className="space-y-4 p-4">
              <QuestionPanel
                question={question}
                onQuestion={setQuestion}
                onExample={insertExample}
                model={model}
                onModel={setModel}
                servers={servers}
                server={server}
                onServer={chooseServer}
                shapeEditor={
                  <AnswerShapeEditor
                    value={answerShape}
                    onChange={changeShape}
                    enforce={enforceShape}
                    onEnforce={setEnforceShape}
                    cantEnforce={cantEnforce}
                    onSuggest={() =>
                      apiClient.suggestShape({ prompt: question, model: model || null, base_url: request.base_url, backend })
                    }
                  />
                }
                whereItRuns={<EndpointBadge endpoint={endpoint} model={model} inline />}
                onTryHere={tryHere}
                here={`${formatClockTenths(time)}${stream.data?.fps ? `, frame ${Math.round(time * stream.data.fps).toLocaleString()}` : ''}`}
                onTryMoments={tryMany}
                tryCount={tryMoments.length}
                momentsFrom={samplingSummary(sampling)}
                busy={busy || anyTryRunning}
                trying={trying}
                disabled={Boolean(noModels) || shapeInvalid}
              />
              <SamplingControls
                key={samplingKey}
                at={debouncedSample}
                sampling={sampling}
                onChange={setSampling}
                count={points.length}
                estimate={runEstimate}
                video={servers.length > 1 || backend !== 'ollama' ? video : undefined}
              />
              <RunControls
                run={run}
                samples={points.length}
                disabled={Boolean(noModels) || !question.trim() || !model || shapeInvalid}
                onRun={runWhole}
                onStop={() => void stop()}
                onMoreVideos={moreVideos}
                onSaveWorkflow={() => void saveWorkflow()}
              />
              <div className="space-y-2 border-t pt-3">
                <h2 className="text-sm font-semibold">History</h2>
                <HistoryList
                  entries={history.data?.entries ?? []}
                  library={history.data?.library ?? []}
                  filters={filters}
                  onFilters={setFilters}
                  shown={shown}
                  canShow={(entry) => entry.video_path === videoPath && shown.length < MAX_SHOWN}
                  restoredId={restoredId}
                  onRestore={(entry) => void restore(entry)}
                  onToggleShow={(entry) =>
                    setShown((prev) => (prev.includes(entry.id) ? prev.filter((x) => x !== entry.id) : [...prev, entry.id].slice(0, MAX_SHOWN)))
                  }
                  onRename={(entry, name) =>
                    void apiClient.updateEntry(entry.id, { name }).then(() => queryClient.invalidateQueries({ queryKey: ['ask'] }))
                  }
                  onStar={(entry, starred) =>
                    void apiClient.updateEntry(entry.id, { starred }).then(() => queryClient.invalidateQueries({ queryKey: ['ask'] }))
                  }
                  onRestoreLibrary={(prompt) => void restoreLibrary(prompt)}
                  onLibraryUpdate={(prompt, change) =>
                    void apiClient
                      .updatePrompt(prompt.sha256, change)
                      .then(() => queryClient.invalidateQueries({ queryKey: ['ask', 'entries'] }))
                  }
                  onLibraryDelete={(prompt) => void forgetQuestion(prompt)}
                  onDelete={(entry, alsoQuestion) =>
                    void apiClient
                      .deleteEntry(entry.id)
                      .then(async () => {
                        setShown((prev) => prev.filter((id) => id !== entry.id));
                        const prompt = (history.data?.library ?? []).find((p) => p.text === entry.prompt);
                        if (alsoQuestion && prompt) await forgetQuestion(prompt);
                        await queryClient.invalidateQueries({ queryKey: ['ask'] });
                      })
                      .catch((e) => setNotice(`Couldn't delete it: ${userMessage(e)}`))
                  }
                />
              </div>
            </Card>

            <div className="min-w-0 space-y-3">
              {/* What was asked about and what was answered, side by side where there's room. */}
              <div className="grid items-start gap-3 xl:grid-cols-[3fr_2fr]">
                <div className="min-w-0 space-y-3">
                  {stream.data ? (
                    <video
                      ref={videoRef}
                      data-testid="ask-video"
                      className="max-h-[45vh] w-full cursor-pointer rounded bg-black"
                      src={apiClient.streamUrl(videoPath, stream.data.token, useCopy)}
                      preload="metadata"
                      onClick={playPause}
                      onPlay={() => setIsPlaying(true)}
                      onPause={() => setIsPlaying(false)}
                      onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
                      onSeeked={(e) => setTime(e.currentTarget.currentTime)}
                      onLoadedMetadata={(e) => {
                        const v = e.currentTarget;
                        if (Number.isFinite(v.duration)) setMediaDuration(v.duration);
                        if (v.videoWidth === 0) setCantPlay(true);
                      }}
                      onError={() => setCantPlay(true)}
                    />
                  ) : stream.isError ? (
                    <Alert variant="destructive" data-testid="stream-error">
                      <AlertDescription>Can't open this video: {userMessage(stream.error)}</AlertDescription>
                    </Alert>
                  ) : (
                    <div className="flex aspect-video items-center justify-center rounded bg-muted">
                      <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
                    </div>
                  )}
                  {stream.data && (
                    <div className="rounded border bg-card px-2 py-1">
                      <PlayerBar
                        isPlaying={isPlaying}
                        currentTime={time}
                        duration={duration}
                        playbackRate={playbackRate}
                        frameRate={stream.data.fps ?? null}
                        selectedLane={points.length ? 'the sampled moments' : null}
                        onPlayPause={playPause}
                        onStep={(seconds) => seek(time + seconds)}
                        onFrameStep={(direction) => seek(time + direction / (stream.data?.fps || 25))}
                        onPreviousEvent={() => stepSample(-1)}
                        onNextEvent={() => stepSample(1)}
                        onSeek={seek}
                        onPlaybackRateChange={(rate) => {
                          setPlaybackRate(rate);
                          if (videoRef.current) videoRef.current.playbackRate = rate;
                        }}
                      />
                    </div>
                  )}
                  {cantPlay && (
                    <Alert data-testid="cant-play">
                      <AlertTriangle className="h-4 w-4" />
                      <AlertDescription className="space-y-2">
                        <p>
                          This browser can't show this video: its format (often H.265) isn't supported here. Questions and runs
                          still work, because the server reads the video itself.
                        </p>
                        <PlayableCopyOffer
                          path={videoPath}
                          onReady={() => {
                            setCantPlay(false);
                            setUseCopy(true);
                          }}
                        />
                      </AlertDescription>
                    </Alert>
                  )}

                  {((sampling.frames ?? 1) > 1 || sampling.clip) && (
                    <div>
                      <p className="text-xs text-muted-foreground">
                        The frames the sample at {debouncedSample !== null ? formatClock(debouncedSample) : '…'} sends:
                      </p>
                      <FrameStrip path={videoPath} t={debouncedSample} sampling={sampling} />
                    </div>
                  )}
                </div>
                {featured && (
                  <Card className="space-y-2 p-3" data-testid="featured-answer">
                    {featuredOf && featuredOf.answers.length > 1 && (
                      <div className="flex items-center gap-2 text-xs text-muted-foreground" data-testid="featured-step">
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-6 px-2"
                          aria-label="Previous moment"
                          disabled={featuredOf.index <= 0}
                          onClick={() => select(featuredOf.entry, featuredOf.answers[featuredOf.index - 1])}
                        >
                          ‹
                        </Button>
                        <span className="tabular-nums">
                          Moment {featuredOf.index + 1} of {featuredOf.answers.length}
                        </span>
                        <Button
                          variant="ghost"
                          size="sm"
                          className="h-6 px-2"
                          aria-label="Next moment"
                          disabled={featuredOf.index >= featuredOf.answers.length - 1}
                          onClick={() => select(featuredOf.entry, featuredOf.answers[featuredOf.index + 1])}
                        >
                          ›
                        </Button>
                        <span>· all of them are in the table below</span>
                      </div>
                    )}
                    <div className="text-sm">
                      <span className="text-muted-foreground tabular-nums">{formatClock(featured.answer.t)} </span>
                      {featured.answer.status === 'answered' && featured.answer.fit === false ? (
                        <Misfit answer={featured.answer} />
                      ) : featured.answer.status === 'answered' && featured.answer.fields ? (
                        <span className="mt-1 grid grid-cols-[max-content_1fr] gap-x-3 gap-y-1" data-testid="featured-fields">
                          {Object.entries(featured.answer.fields).map(([name, value]) => (
                            <span key={name} className="contents">
                              <span className="text-muted-foreground">{name}</span>
                              <span className="font-semibold">{valueWords(value)}</span>
                            </span>
                          ))}
                        </span>
                      ) : featured.answer.status === 'answered' ? (
                        <span className="font-semibold">{featured.answer.label}</span>
                      ) : featured.answer.status === 'error' ? (
                        <span className="text-destructive">No answer: {featured.answer.error}</span>
                      ) : (
                        <span className="italic text-muted-foreground">Skipped: no readable frame here</span>
                      )}
                      {framesSentNote(featured.answer, featured.sampling.frames ?? 1) && (
                        <span className="text-xs text-muted-foreground"> ({framesSentNote(featured.answer, featured.sampling.frames ?? 1)})</span>
                      )}
                    </div>
                    {reasoningOf(featured.answer) && (
                      <p className="whitespace-pre-wrap text-xs text-muted-foreground">{reasoningOf(featured.answer)}</p>
                    )}
                    {/* One frame is already the picture in the player; show it only if that can't. */}
                    {featured.answer.status !== 'skipped' && (cantPlay || (featured.sampling.frames ?? 1) > 1 || featured.sampling.clip) && (
                      <FrameStrip path={videoPath} t={featured.answer.t} sampling={featured.sampling} />
                    )}
                  </Card>
                )}
                {!featured && (
                  <Card className="flex items-center justify-center p-4 text-center text-sm text-muted-foreground">
                    Try the question on a frame: the answer appears here.
                  </Card>
                )}
              </div>
              <Card className="space-y-2 p-3">
                <div className="grid grid-cols-[minmax(120px,200px)_1fr] items-center gap-x-3 gap-y-1">
                  <span />
                  <TimeAxis duration={duration} />
                  <span className="text-xs text-muted-foreground">
                    {points.length} sample{points.length === 1 ? '' : 's'}
                  </span>
                  <div className="relative">
                    <SampleTicks times={points} duration={duration} highlight={nearestSample} onSeek={seek} />
                    <Playhead time={time} duration={duration} />
                  </div>
                  {shownEntries.map((entry) => (
                    <div key={entry.id} className="contents">
                      <LaneLabel title={entryLabel(entry)} subtitle={entryTitle(entry)} />
                      <div className="relative">
                        <AnswerLane<AskAnswer>
                          markers={answersOf(entry)}
                          duration={duration}
                          colourOf={colourFor(entry)}
                          highlight={nearestAnswer}
                          onSeek={(t) => {
                            const answer = answersOf(entry).find((a) => Math.abs(a.t - t) < 1e-6);
                            if (answer) select(entry, answer);
                            else seek(t);
                          }}
                          onHover={(m) => setHovered(m ? { answer: m, sampling: fullSampling(entry.sampling), entry } : null)}
                        />
                        <Playhead time={time} duration={duration} />
                      </div>
                    </div>
                  ))}
                </div>
                {!shownEntries.length && (
                  <p className="text-xs text-muted-foreground">Answers appear here as tracks, one per try or run you show.</p>
                )}
                {[...colours].map(([prompt, { legend }]) => {
                  const entry = shownEntries.find((e) => e.prompt === prompt);
                  const shape = entry ? shapeOf(entry) : null;
                  const field = countedField(shape);
                  // Descriptions differ every time: a key to them says nothing the table doesn't.
                  if (shape && !field) return null;
                  return (
                    legend.length > 0 && (
                      <div key={prompt} className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs" data-testid="answer-legend">
                        {(field || colours.size > 1) && (
                          <span className="text-muted-foreground">{field ? `${field}:` : `${entryTitle({ name: null, prompt })}:`}</span>
                        )}
                        {legend.slice(0, LEGEND_SHOWN).map((item) => (
                          <span key={item.key} className="inline-flex max-w-[16rem] items-center gap-1" title={`${item.label}: ${item.count}`}>
                            <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: item.colour }} aria-hidden="true" />
                            <span className="truncate">{item.label || '(empty)'}</span>
                          </span>
                        ))}
                        {legend.length > LEGEND_SHOWN && <span className="text-muted-foreground">and {legend.length - LEGEND_SHOWN} more</span>}
                      </div>
                    )
                  );
                })}
              </Card>
              <Card className="space-y-3 p-3" data-testid="answers">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="mr-auto text-sm font-semibold">Answers</h2>
                  {shownEntries.length > 1 && tallyEntry && (
                    <select
                      aria-label="Count the answers of"
                      className="h-7 max-w-full rounded-md border border-input bg-background px-1 text-xs"
                      value={tallyEntry.id}
                      onChange={(e) => setTallyId(e.target.value)}
                    >
                      {shownEntries.map((e) => (
                        <option key={e.id} value={e.id}>
                          {entryLabel(e)}
                        </option>
                      ))}
                    </select>
                  )}
                  <Button variant="outline" size="sm" className="gap-1" disabled={!shownEntries.length} onClick={() => void exportShown()}>
                    <Download className="h-4 w-4" /> Export table
                  </Button>
                  {shapedShown.length > 0 && (
                    <Button variant="outline" size="sm" className="gap-1" onClick={() => void exportWide()}>
                      <Download className="h-4 w-4" /> Answers, one column per field (CSV)
                    </Button>
                  )}
                </div>
                {tallyEntry && (
                  <Tally
                    answers={answersOf(tallyEntry)}
                    colour={colourFor(tallyEntry)}
                    shape={shapeOf(tallyEntry)}
                    selected={answersOf(tallyEntry).find((a) => nearestAnswer !== null && Math.abs(a.t - nearestAnswer) < 1e-3) ?? null}
                  />
                )}
                <AnswersTable columns={columns} highlight={nearestAnswer} onSeek={seek} />
              </Card>
            </div>
          </div>
        </>
      )}

      <AlertDialog open={pendingSend !== null} onOpenChange={(open) => !open && setPendingSend(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>Send frames to {endpoint?.host}?</AlertDialogTitle>
            <AlertDialogDescription>
              The model server at {endpoint?.host} is not on this computer or your local network. Frames from your video
              will leave this computer and be sent there. For video of research participants this is usually a question
              for your ethics approval. Agreeing counts for everyone using this VideoAnnotator server.
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>Don't send</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                const action = pendingSend;
                setPendingSend(null);
                if (!endpoint?.baseUrl || !action) return;
                void apiClient
                  .confirmEndpoint(endpoint.baseUrl)
                  .then(async () => {
                    await queryClient.invalidateQueries({ queryKey: ['ask', 'endpoint'] });
                    await queryClient.invalidateQueries({ queryKey: ['videoannotator', 'vlm', 'models'] });
                    await action();
                  })
                  .catch((e) => setNotice(`Couldn't record your agreement: ${userMessage(e)}`));
              }}
            >
              Send to {endpoint?.host}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </div>
  );
};

export default AskAI;
