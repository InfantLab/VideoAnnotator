import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { FileUploader } from '@/components/FileUploader';

const { toast } = vi.hoisted(() => ({ toast: vi.fn() }));
vi.mock('@/hooks/use-toast', async (original) => ({ ...(await original<object>()), useToast: () => ({ toast, toasts: [], dismiss: vi.fn() }), toast }));

const select = (container: HTMLElement, files: File[]) => {
  const input = container.querySelector('input[type="file"]') as HTMLInputElement;
  fireEvent.change(input, { target: { files } });
};

// jsdom can't read a video's length: what matters here is what is said about the files.
vi.mock('@/lib/parsers/merger', async (original) => {
  const real = await original<typeof import('@/lib/parsers/merger')>();
  return { ...real, mergeAnnotationData: (files: Parameters<typeof real.mergeAnnotationData>[0]) => real.mergeAnnotationData(files, undefined, { videoInfo: { filename: 'clip.mp4', duration: 1, width: 1, height: 1, frame_rate: 25 } }) };
});

describe('FileUploader', () => {
  it('labels each file by its content and lets a video + JSON results be opened', async () => {
    const { container } = render(<FileUploader onVideoLoad={vi.fn()} onAnnotationLoad={vi.fn()} />);
    select(container, [
      new File(['x'], 'clip.mp4', { type: 'video/mp4' }),
      new File(
        [JSON.stringify({ annotations: [{ keypoints: [1, 2, 2], bbox: [0, 0, 1, 1] }] })],
        'results.json',
        { type: 'application/json' },
      ),
    ]);

    expect(await screen.findByText('People and pose')).toBeInTheDocument();
    expect(screen.getByText('Video')).toBeInTheDocument();
    expect(screen.queryByText('Not recognised')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Open 2 files' })).toBeEnabled();
  });

  const subtitles = new File(['WEBVTT\n\n00:00.000 --> 00:01.000\nPeek-a-boo'], 'clip_speech_recognition.vtt');

  it("a results folder's people summary is no cause for a warning", async () => {
    toast.mockClear();
    const { container } = render(<FileUploader onVideoLoad={vi.fn()} onAnnotationLoad={vi.fn()} />);
    select(container, [
      new File(['x'], 'clip.mp4', { type: 'video/mp4' }),
      subtitles,
      new File([JSON.stringify({ person_tracks: [] })], 'clip_person_tracks.json', { type: 'application/json' }),
    ]);
    fireEvent.click(await screen.findByRole('button', { name: 'Open 3 files' }));
    await waitFor(() => expect(toast).toHaveBeenCalledWith(expect.objectContaining({ title: 'Files loaded successfully' })));
  });

  it('names a file it had to leave out', async () => {
    toast.mockClear();
    const { container } = render(<FileUploader onVideoLoad={vi.fn()} onAnnotationLoad={vi.fn()} />);
    select(container, [
      new File(['x'], 'clip.mp4', { type: 'video/mp4' }),
      subtitles,
      new File(['{"hello": 1}'], 'other.json', { type: 'application/json' }),
    ]);
    fireEvent.click(await screen.findByRole('button', { name: 'Open 3 files' }));
    await waitFor(() =>
      expect(toast).toHaveBeenCalledWith(expect.objectContaining({ description: "other.json wasn't recognised, so it was left out." })),
    );
  });

  it('a video with only ELAN ground truth can be opened', async () => {
    const { container } = render(<FileUploader onVideoLoad={vi.fn()} onAnnotationLoad={vi.fn()} />);
    select(container, [
      new File(['x'], 'clip.mp4', { type: 'video/mp4' }),
      new File(['<ANNOTATION_DOCUMENT></ANNOTATION_DOCUMENT>'], 'truth.eaf'),
    ]);

    expect(await screen.findByText('ELAN annotations')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Open 2 files' })).toBeEnabled();
  });
});
