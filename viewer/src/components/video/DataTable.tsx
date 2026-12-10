import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { LocateFixed } from 'lucide-react';

import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select';
import { filterRows, rowDetails, shownAtTime } from '@/lib/dataTable';
import { LANE_KINDS, tableKindOf } from '@/lib/laneKinds';
import { formatClockTenths, formatValue } from '@/lib/lanes';
import type { Row } from '@/lib/table/rows';
import { cn } from '@/lib/utils';

export const DATA_ROW_HEIGHT = 24;
const OVERSCAN = 10;
const FALLBACK_VIEWPORT = 600;

interface DataTableProps {
  /** Sorted by start, as the lanes were built from them. */
  rows: Row[];
  currentTime: number;
  /** The row picked on the timeline (SC-005). */
  selectedRow: number | null;
  onRowClick: (index: number) => void;
  filter: string;
  onFilterChange: (kind: string) => void;
  runLabels: Record<string, string>;
}

/** An answer's markdown as plain text: "There are **4** people" reads "There are 4 people" (UAT #46). */
const plain = (text: string) => text.replace(/\*\*|__|`/g, '').replace(/^#+\s*/gm, '').replace(/\s+/g, ' ').trim();

/** Which speaker, person or face, when the row says one and its text doesn't already. */
function trackText(row: Row): string {
  if (!row.track || row.track === row.label) return '';
  if (/^\d+$/.test(row.track)) return row.measure === 'person' ? `person ${row.track}` : `face ${row.track}`;
  // "person_<whole video name>_001" → "person 1", as the timeline names it (UAT #77).
  const person = /^person_.*_(\d+)$/.exec(row.track);
  if (person) return `person ${Number(person[1])}`;
  return row.track;
}

function cellText(row: Row): string {
  if (row.label && row.value !== null) return `${row.label} ${formatValue(row.value)}`;
  if (row.label) return row.measure === 'vlm_label' ? plain(row.label) : row.label;
  if (row.value !== null) return formatValue(row.value);
  return row.confidence !== null ? `confidence ${formatValue(row.confidence)}` : '';
}

/** The video's results table beside the video, following playback (spec 028 US3). */
export function DataTable({ rows, currentTime, selectedRow, onRowClick, filter, onFilterChange, runLabels }: DataTableProps) {
  const [search, setSearch] = useState('');
  const [summary, setSummary] = useState(true);
  const [following, setFollowing] = useState(true);
  const [scrollTop, setScrollTop] = useState(0);
  const [viewport, setViewport] = useState(FALLBACK_VIEWPORT);
  const scroller = useRef<HTMLDivElement>(null);
  // Where we last scrolled to: a scroll landing elsewhere is the reader's.
  const ourScroll = useRef<number | null>(null);
  // A row clicked here also moves the video there, so the table keeps following.
  const clickedHere = useRef(false);

  const kinds = useMemo(() => {
    const present = new Set(rows.map((r) => tableKindOf(r).kind));
    const known = LANE_KINDS.filter((k) => present.has(k.kind)).map((k) => ({ kind: k.kind, label: k.label }));
    const other = [...present].filter((k) => !known.some((x) => x.kind === k)).map((k) => ({ kind: k, label: k }));
    return [...known, ...other];
  }, [rows]);
  const kind = filter === 'all' || kinds.some((k) => k.kind === filter) ? filter : 'all';
  const shown = useMemo(() => filterRows(rows, kind, search, summary), [rows, kind, search, summary]);
  const playing = shownAtTime(rows, shown, currentTime);
  const selectedPosition = selectedRow === null ? -1 : shown.indexOf(selectedRow);
  // While following, a picked row at the playhead's moment stays the highlighted one, not
  // whichever other row starts at the same time.
  const pickedIsPlaying =
    selectedPosition >= 0 && playing >= 0 && rows[shown[selectedPosition]]?.start === rows[shown[playing]]?.start;
  const highlight = selectedPosition >= 0 && (!following || pickedIsPlaying) ? selectedPosition : playing;

  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && el.clientHeight > 0) setViewport(el.clientHeight);
  }, []);

  const scrollToPosition = (position: number) => {
    const el = scroller.current;
    if (!el || position < 0) return;
    const top = position * DATA_ROW_HEIGHT;
    const height = el.clientHeight || viewport;
    if (top >= el.scrollTop && top + DATA_ROW_HEIGHT <= el.scrollTop + height) return;
    el.scrollTop = Math.max(0, top - height / 3);
    ourScroll.current = el.scrollTop;
    setScrollTop(el.scrollTop);
  };

  useEffect(() => {
    if (following) scrollToPosition(playing);
  }, [following, playing]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    const fromHere = clickedHere.current;
    clickedHere.current = false;
    if (selectedPosition >= 0) {
      // Picked on the timeline: the video stays where it is, so stop here to show the row.
      if (!fromHere) setFollowing(false);
      scrollToPosition(selectedPosition);
    }
  }, [selectedRow]); // eslint-disable-line react-hooks/exhaustive-deps

  // A filter that shortens the list can leave the old scroll position past its end.
  const top = Math.min(scrollTop, Math.max(0, shown.length * DATA_ROW_HEIGHT - viewport));
  const first = Math.max(0, Math.floor(top / DATA_ROW_HEIGHT) - OVERSCAN);
  const last = Math.min(shown.length, Math.ceil((top + viewport) / DATA_ROW_HEIGHT) + OVERSCAN);

  return (
    <div className="flex h-full min-h-0 flex-col text-xs" data-testid="data-table">
      <div className="flex items-center gap-2 px-3 pb-2">
        <Select value={kind} onValueChange={onFilterChange}>
          <SelectTrigger className="h-7 w-32 text-xs" aria-label="Track">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value="all">All tracks</SelectItem>
            {kinds.map((k) => (
              <SelectItem key={k.kind} value={k.kind}>
                {k.label}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Input
          className="h-7 text-xs"
          placeholder="Search"
          aria-label="Search the rows"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>
      <div className="flex items-center justify-between px-3 pb-1 text-muted-foreground">
        <span className="flex items-center gap-2">
          <span className="inline-flex rounded-md border p-0.5" role="radiogroup" aria-label="Rows shown">
            {[
              { on: true, label: 'Summary', title: 'One row per turn, scene, emotion or answer' },
              { on: false, label: 'All rows', title: 'Every row of the results, with every score' },
            ].map((choice) => (
              <button
                key={choice.label}
                type="button"
                className={cn('rounded px-1.5 py-0.5', summary === choice.on ? 'bg-muted text-foreground' : 'hover:text-foreground')}
                role="radio"
                aria-checked={summary === choice.on}
                title={choice.title}
                onClick={() => setSummary(choice.on)}
              >
                {choice.label}
              </button>
            ))}
          </span>
          <span data-testid="row-count">
            {summary
              ? `${shown.length.toLocaleString()} ${shown.length === 1 ? 'event' : 'events'}`
              : shown.length === rows.length
                ? `${rows.length.toLocaleString()} rows`
                : `${shown.length.toLocaleString()} of ${rows.length.toLocaleString()} rows`}
          </span>
        </span>
        {/* Like a transcript: it follows the video until you scroll it, then offers the way back.
            Clicking a row moves the video, so it keeps following (UAT #80, #84). */}
        {following ? (
          <span
            className="flex h-6 items-center px-2 text-xs text-muted-foreground"
            title="The highlighted row is the one at the playhead, and the table scrolls with the video. Scroll the table to look elsewhere; click a row to move the video there."
            data-testid="follow-state"
          >
            <LocateFixed className="mr-1 h-3 w-3" aria-hidden="true" />
            Following the video
          </span>
        ) : (
          <Button
            variant="outline"
            size="sm"
            className="h-6 border-primary px-2 text-xs text-primary"
            title="Scroll back to the row at the playhead, and follow the video again"
            onClick={() => setFollowing(true)}
          >
            <LocateFixed className="mr-1 h-3 w-3" aria-hidden="true" />
            Back to the video
          </Button>
        )}
      </div>
      <div
        ref={scroller}
        className="relative min-h-0 flex-1 overflow-y-auto border-t"
        role="table"
        aria-label="Results for this video"
        aria-rowcount={shown.length}
        onScroll={(e) => {
          setScrollTop(e.currentTarget.scrollTop);
          const ours = ourScroll.current !== null && Math.abs(e.currentTarget.scrollTop - ourScroll.current) < 2;
          ourScroll.current = null;
          if (!ours) setFollowing(false);
        }}
      >
        <div style={{ height: shown.length * DATA_ROW_HEIGHT, position: 'relative' }}>
          {shown.slice(first, last).map((index, i) => {
            const row = rows[index];
            const position = first + i;
            const text = cellText(row);
            return (
              <div
                key={index}
                role="row"
                aria-rowindex={position + 1}
                aria-selected={position === highlight}
                className={cn(
                  'absolute inset-x-0 flex cursor-pointer items-center gap-2 px-3 hover:bg-muted/60',
                  position === highlight && 'bg-primary/15',
                  row.measure === 'note' && 'italic text-amber-700 dark:text-amber-400',
                  selectedRow === index && 'outline outline-1 outline-primary',
                )}
                style={{ top: position * DATA_ROW_HEIGHT, height: DATA_ROW_HEIGHT }}
                title={rowDetails(row, runLabels[row.run])}
                onClick={() => {
                  clickedHere.current = true;
                  setFollowing(true);
                  onRowClick(index);
                }}
                data-testid="data-row"
                data-row={index}
                data-note={row.measure === 'note' || undefined}
              >
                <span role="cell" className="w-12 shrink-0 font-mono text-muted-foreground">
                  {formatClockTenths(row.start)}
                </span>
                <span role="cell" className="w-20 shrink-0 truncate">
                  {tableKindOf(row).label}
                </span>
                <span role="cell" className="w-20 shrink-0 truncate text-muted-foreground" title={row.track || undefined}>
                  {trackText(row)}
                </span>
                <span role="cell" className="min-w-0 flex-1 truncate">
                  {text}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
