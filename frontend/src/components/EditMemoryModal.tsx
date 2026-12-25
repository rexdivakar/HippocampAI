import { useState, useEffect, useId, useRef, type FormEvent } from 'react';
import { X, Edit, Save } from 'lucide-react';
import type { Memory, MemoryType } from '../types';

interface EditMemoryModalProps {
  memory: Memory | null;
  isOpen: boolean;
  onClose: () => void;
  onSubmit: (memoryId: string, data: {
    text?: string;
    type?: MemoryType;
    importance?: number;
    tags?: string[];
    metadata?: Record<string, any>;
  }) => Promise<void>;
}

export function EditMemoryModal({ memory, isOpen, onClose, onSubmit }: EditMemoryModalProps) {
  const [text, setText] = useState('');
  const [importance, setImportance] = useState(5);
  const [tags, setTags] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const formId = useId();
  const submitting = useRef(false);
  const dialogRef = useRef<HTMLDialogElement>(null);
  const textRef = useRef<HTMLTextAreaElement>(null);

  // Initialize form with memory data when modal opens
  useEffect(() => {
    if (memory && isOpen) {
      setText(memory.text);
      setImportance(memory.importance);
      setTags(memory.tags?.join(', ') || '');
      setError('');
    }
  }, [memory, isOpen]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!isOpen || !memory || !dialog) return;
    const previousFocus = document.activeElement;
    if (!dialog.open) dialog.showModal();
    textRef.current?.focus();
    return () => {
      if (dialog.open) dialog.close();
      if (previousFocus instanceof HTMLElement && previousFocus.isConnected) {
        previousFocus.focus();
      }
    };
  }, [isOpen, memory]);

  if (!isOpen || !memory) return null;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (submitting.current) return;
    setError('');

    if (!text.trim()) {
      setError('Memory text is required');
      return;
    }

    submitting.current = true;
    setLoading(true);

    try {
      await onSubmit(memory.id, {
        text: text.trim(),
        importance,
        tags: tags.split(',').map(t => t.trim()).filter(Boolean),
      });

      onClose();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Failed to update memory');
      console.error('Update memory error:', err);
    } finally {
      submitting.current = false;
      setLoading(false);
    }
  };

  const handleClose = () => {
    if (!submitting.current) {
      setError('');
      onClose();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={`${formId}-title`}
      onCancel={(event) => {
        event.preventDefault();
        handleClose();
      }}
      className="fixed inset-0 m-0 max-h-none max-w-none h-full w-full bg-transparent backdrop:bg-black/60 backdrop:backdrop-blur-sm p-4 pt-20 overflow-y-auto"
    >
      <div className="bg-white rounded-xl shadow-2xl max-w-2xl w-full mx-auto my-8 overflow-hidden border border-gray-100">
        {/* Header */}
        <div className="flex items-center justify-between px-6 py-5 border-b border-gray-100">
          <div className="flex items-center space-x-3">
            <div className="w-10 h-10 rounded-lg bg-gradient-to-br from-amber-500 to-orange-500 flex items-center justify-center shadow-lg shadow-amber-500/30">
              <Edit className="w-5 h-5 text-white" />
            </div>
            <div>
              <h2 id={`${formId}-title`} className="text-xl font-semibold text-gray-900">Edit Memory</h2>
              <p className="text-sm text-gray-500">Update memory details and metadata</p>
            </div>
          </div>

          <button
            type="button"
            aria-label="Close edit memory dialog"
            onClick={handleClose}
            disabled={loading}
            className="p-2 hover:bg-gray-100 rounded-lg transition-colors disabled:opacity-50 text-gray-400 hover:text-gray-600"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Form */}
        <form id={formId} onSubmit={handleSubmit} className="p-6">
          <div className="space-y-6">
            {/* Memory ID Display */}
            <div className="bg-gray-50 rounded-lg p-3">
              <p className="text-xs text-gray-500 font-mono">
                ID: {memory.id}
              </p>
            </div>

            {/* Memory Text */}
            <div>
              <label htmlFor="edit-text" className="block text-sm font-medium text-gray-700 mb-2">
                Memory Text <span className="text-red-500">*</span>
              </label>
              <textarea
                id="edit-text"
                ref={textRef}
                value={text}
                onChange={(e) => setText(e.target.value)}
                rows={5}
                className="input resize-none"
                placeholder="Enter the memory content..."
                disabled={loading}
                required
              />
              <p className="mt-1 text-xs text-gray-500">
                Update the main content of your memory.
              </p>
            </div>

            {/* Type is read-only until the backend supports safe collection relocation. */}
            <div>
              <p className="block text-sm font-medium text-gray-700 mb-2">Memory Type</p>
              <span className="inline-flex rounded-lg bg-gray-100 px-4 py-2 text-sm font-medium text-gray-700">
                {memory.type}
              </span>
              <p className="mt-2 text-xs text-gray-500">
                Type cannot be changed after creation.
              </p>
            </div>

            {/* Importance */}
            <div>
              <label htmlFor="edit-importance" className="block text-sm font-medium text-gray-700 mb-2">
                Importance: {importance}/10
              </label>
              <input
                type="range"
                id="edit-importance"
                min="0"
                max="10"
                step="0.5"
                value={importance}
                onChange={(e) => setImportance(parseFloat(e.target.value))}
                disabled={loading}
                className="w-full"
              />
              <div className="flex justify-between text-xs text-gray-500 mt-1">
                <span>Low</span>
                <span>Medium</span>
                <span>High</span>
              </div>
            </div>

            {/* Tags */}
            <div>
              <label htmlFor="edit-tags" className="block text-sm font-medium text-gray-700 mb-2">
                Tags
              </label>
              <input
                type="text"
                id="edit-tags"
                value={tags}
                onChange={(e) => setTags(e.target.value)}
                className="input"
                placeholder="work, personal, project (comma-separated)"
                disabled={loading}
              />
              <p className="mt-1 text-xs text-gray-500">
                Comma-separated tags to help organize and find this memory.
              </p>
            </div>

            {/* Memory Stats */}
            <div className="grid grid-cols-3 gap-4">
              <div className="bg-gray-50 rounded-lg p-3">
                <p className="text-xs text-gray-500">Access Count</p>
                <p className="text-lg font-semibold text-gray-900">{memory.access_count}</p>
              </div>
              <div className="bg-gray-50 rounded-lg p-3">
                <p className="text-xs text-gray-500">Confidence</p>
                <p className="text-lg font-semibold text-gray-900">{(memory.confidence * 100).toFixed(0)}%</p>
              </div>
              <div className="bg-gray-50 rounded-lg p-3">
                <p className="text-xs text-gray-500">Created</p>
                <p className="text-sm font-medium text-gray-900">
                  {new Date(memory.created_at).toLocaleDateString()}
                </p>
              </div>
            </div>

            {/* Error Message */}
            {error && (
              <div role="alert" className="bg-red-50 border border-red-200 rounded-lg p-3">
                <p className="text-sm text-red-600">{error}</p>
              </div>
            )}
          </div>
        </form>

        {/* Footer Actions */}
        <div className="flex items-center justify-end space-x-3 px-6 py-4 border-t border-gray-100 bg-gray-50/50">
          <button
            type="button"
            onClick={handleClose}
            disabled={loading}
            className="px-4 py-2.5 text-sm font-medium text-gray-700 hover:bg-gray-100 rounded-lg transition-colors disabled:opacity-50"
          >
            Cancel
          </button>
          <button
            type="submit"
            form={formId}
            disabled={loading || !text.trim()}
            className="px-4 py-2.5 text-sm font-medium bg-amber-600 hover:bg-amber-700 text-white rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed flex items-center space-x-2 shadow-sm"
          >
            <Save className="w-4 h-4" />
            <span>{loading ? 'Saving...' : 'Save Changes'}</span>
          </button>
        </div>
      </div>
    </dialog>
  );
}
