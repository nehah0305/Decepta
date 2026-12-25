// What: This file implements the FileUploader module in frontend/src/components/ui/FileUploader.tsx.
// How: Validates drag-and-drop or browsed media files by MIME type and extension on a clean light dropzone.
// Input: DetectionType ('video' | 'audio'), selected File or null, and onFileSelect callback.
// Output: Accessible file dropzone UI and selected file metadata preview.

import { UploadCloud, X } from 'lucide-react'
import { useRef, useState } from 'react'
import type { DetectionType } from '../../types'
import { Button } from './Button'

interface FileUploaderProps {
  acceptType: DetectionType
  file: File | null
  onFileSelect: (file: File | null) => void
}

const acceptedExtensionsMap: Record<DetectionType, string[]> = {
  video: ['.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'],
  audio: ['.wav', '.mp3', '.m4a', '.ogg', '.flac', '.aac', '.webm'],
}

const formatSize = (bytes: number) => {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
}

export const FileUploader = ({ acceptType, file, onFileSelect }: FileUploaderProps) => {
  const inputRef = useRef<HTMLInputElement | null>(null)
  const [isOver, setIsOver] = useState(false)
  const [error, setError] = useState('')

  const accept =
    acceptType === 'video'
      ? 'video/*,.mp4,.mov,.mkv,.webm,.avi,.m4v'
      : 'audio/*,.wav,.mp3,.m4a,.ogg,.flac,.aac'

  const validate = (nextFile: File) => {
    const ext = `.${nextFile.name.split('.').pop()?.toLowerCase() ?? ''}`
    const mimeMatches =
      (acceptType === 'video' && nextFile.type.startsWith('video/')) ||
      (acceptType === 'audio' && nextFile.type.startsWith('audio/'))
    const extMatches = acceptedExtensionsMap[acceptType].includes(ext)

    if (!mimeMatches && !extMatches) {
      setError(
        `Unsupported file format. Please upload a valid ${acceptType} file (${acceptedExtensionsMap[acceptType]
          .join(', ')
          .toUpperCase()}).`,
      )
      onFileSelect(null)
      return
    }

    setError('')
    onFileSelect(nextFile)
  }

  const onDropFile = (event: React.DragEvent<HTMLButtonElement>) => {
    event.preventDefault()
    setIsOver(false)
    const droppedFile = event.dataTransfer.files[0]
    if (droppedFile) {
      validate(droppedFile)
    }
  }

  return (
    <div className="space-y-3">
      <button
        type="button"
        onDragOver={(event) => {
          event.preventDefault()
          setIsOver(true)
        }}
        onDragLeave={() => setIsOver(false)}
        onDrop={onDropFile}
        onClick={() => inputRef.current?.click()}
        className={`group w-full rounded-xl border border-dashed p-8 text-left transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500/40 ${
          isOver
            ? 'border-indigo-500 bg-indigo-50/70'
            : 'border-slate-300 bg-slate-50/70 hover:border-slate-400 hover:bg-slate-50'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept={accept}
          className="sr-only"
          onChange={(event) => {
            const selected = event.target.files?.[0]
            if (selected) {
              validate(selected)
            }
          }}
        />
        <div className="mx-auto max-w-md text-center">
          <div className="mx-auto mb-3 grid h-11 w-11 place-items-center rounded-xl border border-slate-200 bg-white text-indigo-600 shadow-xs">
            <UploadCloud className="h-5 w-5" />
          </div>
          <p className="text-base font-semibold text-slate-900">
            Drop {acceptType === 'video' ? 'video' : 'audio'} file here or browse
          </p>
          <p className="mt-1 text-xs text-slate-500">
            Supported: {acceptedExtensionsMap[acceptType].map((e) => e.slice(1).toUpperCase()).join(', ')}
          </p>
        </div>
      </button>

      {file ? (
        <div className="rounded-xl border border-slate-200 bg-slate-50 px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="truncate text-sm font-medium text-slate-900">{file.name}</p>
              <p className="text-xs text-slate-500">
                {file.type || 'Media file'} • {formatSize(file.size)}
              </p>
            </div>
            <Button
              type="button"
              variant="ghost"
              className="p-2"
              aria-label="Remove selected file"
              onClick={() => {
                onFileSelect(null)
                setError('')
                if (inputRef.current) {
                  inputRef.current.value = ''
                }
              }}
            >
              <X className="h-4 w-4" />
            </Button>
          </div>
        </div>
      ) : null}

      {error ? <p className="text-xs text-rose-600">{error}</p> : null}
    </div>
  )
}
