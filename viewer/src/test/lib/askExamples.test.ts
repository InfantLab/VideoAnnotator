import { expect, it } from 'vitest';
import { shapeProblem } from '@/lib/answerShape';
import { EXAMPLE_QUESTIONS } from '@/lib/askExamples';

it('every example has fields the server accepts, or free text', () => {
  for (const { title, shape } of EXAMPLE_QUESTIONS) expect(shape ? shapeProblem(shape) : null, title).toBeNull();
});
