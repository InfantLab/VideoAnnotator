import { readJson, valueWords } from '@/lib/answerColours';
import type { AskAnswer } from '@/types/ask';

/**
 * An answer that didn't fit its fields: what the model said first, then why it
 * can't go in the results as fields. A misfit is still never drawn as a value.
 */
export function Misfit({ answer }: { answer: AskAnswer }) {
  const read = readJson(answer.raw_response);
  const nested = read ? Object.keys(read).find((name) => read[name] !== null && typeof read[name] === 'object') : undefined;
  return (
    <span className="inline-block" data-testid="misfit">
      {read ? (
        <span className="flex flex-col" data-testid="misfit-reply">
          {Object.entries(read).map(([name, value]) => (
            <span key={name} className="break-words">
              <span className="text-muted-foreground">{name}</span> {valueWords(value)}
            </span>
          ))}
        </span>
      ) : (
        answer.raw_response && <span className="block whitespace-pre-wrap break-words">{answer.raw_response}</span>
      )}
      <span className="block text-xs text-amber-700 dark:text-amber-400">
        {nested ? (
          <>
            Didn't fit: “{nested}” came back with several parts, and a field holds one answer. Make a field for each, such as
            “Adult action” and “Infant action”, or use Free text.
          </>
        ) : (
          <>Didn't fit: {answer.fit_problem}</>
        )}
      </span>
    </span>
  );
}
