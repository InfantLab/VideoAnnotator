import { AlertTriangle, Shuffle } from 'lucide-react';
import { readJson, reasoningOf, valueWords } from '@/lib/answerColours';
import { alignRows, framesSentNote, repeatsDiffer } from '@/lib/ask';
import { formatClock } from '@/lib/lanes';
import { cn } from '@/lib/utils';
import { countedField } from '@/lib/answerShape';
import type { AnswerShape, AskAnswer } from '@/types/ask';
import { Misfit } from './Misfit';

export interface AnswerColumn {
  key: string;
  title: string;
  subtitle: string;
  answers: AskAnswer[];
  /** Frames per sample asked for, to say when fewer were sent. */
  frames: number;
  /** Each answer's colour, as on the timeline (UAT #23). */
  colour?: (answer: Pick<AskAnswer, 'label' | 'fields'>) => string;
  /** The fields asked for; null for free text. */
  shape?: AnswerShape | null;
}

interface AnswersTableProps {
  columns: AnswerColumn[];
  highlight: number | null;
  onSeek: (t: number) => void;
}

/** Marks a moment tried more than once with different answers. */
function Differs({ answers }: { answers: AskAnswer[] }) {
  if (!repeatsDiffer(answers)) return null;
  return (
    <span
      data-testid="repeat-differs"
      className="text-amber-600"
      title={`Tried ${answers.length} times: ${answers.map((a) => (a.status === 'answered' ? a.label : a.status)).join(', ')}`}
    >
      <Shuffle className="h-3 w-3" />
    </span>
  );
}

/** The fields of a fitting answer, given as fields or read from a JSON reply. */
const fieldsOf = (a: AskAnswer) => (a.status === 'answered' && a.fit !== false ? a.fields ?? readJson(a.label) : null);

/** The names to give a column each: one question on show, every fitting answer in fields; else none. */
function fieldColumns(columns: AnswerColumn[]): string[] | null {
  if (columns.length !== 1) return null;
  const names = new Set((columns[0].shape ?? []).map((f) => f.name));
  for (const a of columns[0].answers) {
    if (a.status !== 'answered' || a.fit === false) continue;
    const fields = fieldsOf(a);
    if (!fields) return null;
    Object.keys(fields).forEach((name) => names.add(name));
  }
  return names.size ? [...names] : null;
}

function AnswerCell({ answers, frames, colour }: { answers: AskAnswer[]; frames: number; colour?: AnswerColumn['colour'] }) {
  if (!answers.length) return <span className="text-muted-foreground">·</span>;
  const last = answers[answers.length - 1];
  // A free-text reply that is JSON, shown as its fields; what's stored is the reply as given (D4, UAT #27).
  const read = !last.fields && last.status === 'answered' ? readJson(last.label) : null;
  const fields = last.fields ?? read;
  const note = framesSentNote(last, frames);
  return (
    <span className="inline-flex items-start gap-1">
      {colour && last.status === 'answered' && last.fit !== false && (
        <span className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: colour(last) }} aria-hidden="true" />
      )}
      {last.status === 'error' ? (
        <span className="inline-flex items-center gap-1 text-destructive" title={last.error ?? undefined}>
          <AlertTriangle className="h-3 w-3" /> no answer
        </span>
      ) : last.status === 'skipped' ? (
        <span className="text-muted-foreground italic" title={last.error ?? undefined}>
          skipped
        </span>
      ) : last.fit === false ? (
        <Misfit answer={last} />
      ) : fields ? (
        <span className="flex flex-col" data-testid="answer-fields">
          {Object.entries(fields).map(([name, value]) => (
            <span key={name} className="text-xs">
              <span className="text-muted-foreground">{name}</span> <span className="font-medium">{valueWords(value)}</span>
            </span>
          ))}
          {read && (
            <span className="text-[10px] text-muted-foreground" title={last.label ?? undefined} data-testid="read-from-reply">
              read from the reply
            </span>
          )}
        </span>
      ) : (
        <span className="font-medium">{last.label}</span>
      )}
      {note && <span className="text-xs text-muted-foreground">({note})</span>}
      <Differs answers={answers} />
    </span>
  );
}

/** A row's answer, a cell per field; one that has no fields to show takes the whole width. */
function FieldCells({ answers, names, column, dotted }: { answers: AskAnswer[]; names: string[]; column: AnswerColumn; dotted?: string }) {
  const last = answers[answers.length - 1];
  const fields = last ? fieldsOf(last) : null;
  if (!fields) {
    return (
      <td colSpan={names.length} className="px-2 py-1">
        <AnswerCell answers={answers} frames={column.frames} colour={column.colour} />
      </td>
    );
  }
  const note = framesSentNote(last, column.frames);
  return (
    <>
      {names.map((name, i) => (
        <td key={name} className="px-2 py-1" data-testid="answer-field">
          <span className="inline-flex items-start gap-1.5">
            {column.colour && name === dotted && (
              <span className="mt-1 h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: column.colour(last) }} aria-hidden="true" />
            )}
            <span>{fields[name] === undefined || fields[name] === null ? '·' : valueWords(fields[name])}</span>
            {i === 0 && note && <span className="text-xs text-muted-foreground">({note})</span>}
            {i === 0 && <Differs answers={answers} />}
          </span>
          {i === 0 && !last.fields && (
            <span className="block text-[10px] text-muted-foreground" title={last.label ?? undefined} data-testid="read-from-reply">
              read from the reply
            </span>
          )}
        </td>
      ))}
    </>
  );
}

/** One row per sample time; one answer column per shown entry (FR-007). */
export function AnswersTable({ columns, highlight, onSeek }: AnswersTableProps) {
  const rows = alignRows(columns.map((c) => c.answers));
  const single = columns.length === 1;
  const fields = fieldColumns(columns);
  const dotted = countedField(columns[0]?.shape) ?? (columns[0]?.shape ? undefined : fields?.[0]);
  const withReasoning = single && columns[0].answers.some((a) => reasoningOf(a));
  if (!rows.length) {
    return <p className="p-4 text-sm text-muted-foreground">No answers yet. Try the question on a frame.</p>;
  }
  return (
    <div className="max-h-[60vh] overflow-auto rounded border">
      <table className="w-full text-sm" data-testid="answers-table">
        <thead className="sticky top-0 bg-muted/80 text-left text-xs">
          <tr>
            <th className="px-2 py-1 font-medium">Time</th>
            <th className="px-2 py-1 font-medium">Frames</th>
            {fields?.map((name) => (
              <th key={name} className="px-2 py-1 font-medium">
                {name}
              </th>
            ))}
            {!fields && columns.map((c) => (
              <th key={c.key} className="px-2 py-1 font-medium" title={c.subtitle}>
                {single ? 'Answer' : c.title}
              </th>
            ))}
            {withReasoning && <th className="px-2 py-1 font-medium">Reasoning</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const first = row.cells.find((c) => c.length)?.[0];
            const selected = highlight !== null && Math.abs(row.t - highlight) < 1e-3;
            return (
              <tr
                key={row.t}
                data-testid="answer-row"
                data-selected={selected ? 'true' : 'false'}
                className={cn('cursor-pointer border-t align-top hover:bg-muted/50', selected && 'bg-primary/10')}
                onClick={() => onSeek(row.t)}
              >
                <td className="whitespace-nowrap px-2 py-1 tabular-nums">{formatClock(row.t)}</td>
                <td className="whitespace-nowrap px-2 py-1 text-xs text-muted-foreground tabular-nums">
                  {first?.frame_numbers?.join(', ')}
                </td>
                {fields && <FieldCells answers={row.cells[0]} names={fields} column={columns[0]} dotted={dotted} />}
                {!fields && row.cells.map((answers, i) => (
                  <td key={columns[i].key} className="px-2 py-1 align-top" title={answers.length ? reasoningOf(answers[answers.length - 1]) || undefined : undefined}>
                    <AnswerCell answers={answers} frames={columns[i].frames} colour={columns[i].colour} />
                  </td>
                ))}
                {withReasoning && (
                  <td className="max-w-md px-2 py-1 text-xs text-muted-foreground">
                    <span className="line-clamp-2 whitespace-pre-wrap">
                      {row.cells[0].length ? reasoningOf(row.cells[0][row.cells[0].length - 1]) : ''}
                    </span>
                  </td>
                )}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
