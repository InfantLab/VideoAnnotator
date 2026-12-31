/** A shaped answer that didn't fit is shown as such, never as a value (spec 033, Principle VI). */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { AnswerLane } from '@/components/lanes/AnswerLane';
import { AnswersTable } from '@/components/ask/AnswersTable';
import { Tally } from '@/components/ask/Tally';
import type { AskAnswer } from '@/types/ask';

const fits: AskAnswer = {
  t: 0, status: 'answered', label: 'yes', fields: { touch: 'yes', initiator: 'adult' }, fit: true,
  frame_numbers: [0], frame_times: [0], raw_response: '{"touch":"yes","initiator":"adult"}',
};  // prettier-ignore
const misfit: AskAnswer = {
  t: 5, status: 'answered', label: "DIDN'T FIT", fields: {}, fit: false, fit_problem: "The reply isn't JSON.",
  frame_numbers: [125], frame_times: [5], raw_response: 'TOUCH',
};  // prettier-ignore

describe('misfits', () => {
  it('the table shows fields, and a misfit with its problem and the reply', () => {
    render(<AnswersTable columns={[{ key: 'e', title: 'q', subtitle: '', answers: [fits, misfit], frames: 1 }]} highlight={null} onSeek={() => undefined} />);
    // A column per field, and the misfit across them.
    expect(screen.getAllByRole('columnheader').map((h) => h.textContent)).toEqual(['Time', 'Frames', 'touch', 'initiator']);
    expect(screen.getAllByTestId('answer-field').map((c) => c.textContent)).toEqual(['yes', 'adult']);
    expect(screen.getByTestId('misfit').closest('td')).toHaveAttribute('colspan', '2');
    expect(screen.getByTestId('misfit')).toHaveTextContent("Didn't fit: The reply isn't JSON.");
    expect(screen.getByText('TOUCH')).toBeInTheDocument();
  });

  it("shows what the model said when it answers with parts, and what to do", () => {
    const parts = {
      ...misfit,
      fit_problem: 'person: [{"age": "adult"}] is not one of age, action',
      raw_response: '```json\n{"scene": "a living room", "person": [{"age": "adult", "action": "smiling"}, {"age": "infant", "action": "held"}]}\n```',
    };
    render(<AnswersTable columns={[{ key: 'e', title: 'q', subtitle: '', answers: [parts], frames: 1 }]} highlight={null} onSeek={() => undefined} />);
    expect(screen.getByTestId('misfit-reply')).toHaveTextContent('person age adult, action smiling; age infant, action held');
    expect(screen.getByTestId('misfit')).toHaveTextContent('a field holds one answer');
  });

  it('the tally counts misfits apart from the values', () => {
    render(<Tally answers={[fits, misfit, misfit]} />);
    // Field by field (UAT #24).
    expect(screen.getAllByTestId('tally-field').map((f) => f.textContent)).toEqual(['touchyes 1', 'initiatoradult 1']);
    expect(screen.getByTestId('tally-misfits')).toHaveTextContent("didn't fit 2");
  });

  it('the lane draws a misfit as its own mark', () => {
    render(<AnswerLane markers={[fits, misfit]} duration={10} colourOf={() => 'hsl(120, 70%, 50%)'} />);
    const [a, b] = screen.getAllByTestId('answer-marker');
    expect(a).toHaveAttribute('data-status', 'answered');
    expect(b).toHaveAttribute('data-status', 'misfit');
    expect(b).toHaveAttribute('aria-label', "0:05.0: didn't fit the answer shape");
  });
});
