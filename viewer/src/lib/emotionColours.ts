/**
 * One colour per emotion, on the timeline and on the video (viewer design D8).
 * Chosen so every pair stays apart in normal, protan, deutan and tritan vision,
 * grey included; that needs light and dark colours, so a colour never stands
 * alone: blocks carry the word, a tooltip and a legend.
 */
const COLOURS: Record<string, string> = {
  happy: '#f6c924',
  surprise: '#fe6b00',
  neutral: '#9ea3ab',
  sad: '#246db2',
  fear: '#b05afe',
  angry: '#ba107b',
  disgust: '#20f1c5',
  contempt: '#794919',
};

/** Models name the same emotion differently. */
const ALIASES: Record<string, string> = {
  happiness: 'happy',
  surprised: 'surprise',
  sadness: 'sad',
  anger: 'angry',
  fearful: 'fear',
  disgusted: 'disgust',
};

/** null for an emotion without a colour of its own (LAION's finer ones). */
export const emotionColour = (emotion: string): string | null => {
  const name = emotion.toLowerCase();
  return COLOURS[ALIASES[name] ?? name] ?? null;
};

/** Black or white, whichever reads better on `hex`. */
export function inkOn(hex: string): string {
  if (!/^#[0-9a-f]{6}$/i.test(hex)) return '#000000';
  const [r, g, b] = [1, 3, 5].map((i) => {
    const c = parseInt(hex.slice(i, i + 2), 16) / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.179 ? '#000000' : '#ffffff';
}
