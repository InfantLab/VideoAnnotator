/**
 * Example questions for Ask AI (spec 027 R17). Choosing one sets the question
 * and its fields together; without `shape` the answer is free text.
 */
import type { AnswerShape } from '@/types/ask';

export interface ExampleQuestion {
  title: string;
  text: string;
  shape?: AnswerShape;
}

export const EXAMPLE_QUESTIONS: ExampleQuestion[] = [
  {
    title: 'Scene and people',
    text: 'Describe the scene, how many people you can see, and what the adult and the infant are each doing.',
    shape: [
      { name: 'Scene', kind: 'text' },
      { name: 'People', kind: 'number' },
      { name: 'Adult action', kind: 'text' },
      { name: 'Infant action', kind: 'text' },
    ],
  },
  {
    title: 'Touch',
    text: "Is the adult's hand or arm touching the infant's body? Overlap caused only by the camera angle is not touch.",
    shape: [{ name: 'Touching', kind: 'yes_no' }],
  },
  {
    title: 'Gaze',
    text: 'Where is the infant looking?',
    shape: [{ name: 'Infant gaze', kind: 'choice', values: ['at the caregiver', 'at an object', 'elsewhere', "can't tell"] }],
  },
  {
    title: 'Number of people',
    text: 'How many people can you see?',
    shape: [{ name: 'People', kind: 'number' }],
  },
  {
    title: 'Infant posture',
    text: "What is the infant's posture?",
    shape: [{ name: 'Posture', kind: 'choice', values: ['lying', 'sitting', 'standing', 'held', "can't tell"] }],
  },
  {
    title: 'Activity',
    text: 'What is happening?',
    shape: [{ name: 'Activity', kind: 'choice', values: ['feeding', 'playing', 'reading', 'changing', 'sleeping', 'other'] }],
  },
  {
    title: 'Describe',
    text: 'Describe what is happening in one sentence.',
  },
];
