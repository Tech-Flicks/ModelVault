import { Clock } from 'lucide-react'
import { useState } from 'react'
import { clock } from './format'
import { Button, Dialog, Field } from './ui'

const KEY = 'start-later'

/** The next moment this browser's clock shows the given time, in Unix seconds. */
function next(time: string): number {
  const [hours, minutes] = time.split(':').map(Number)
  const d = new Date()
  d.setHours(hours, minutes, 0, 0)
  if (d.getTime() <= Date.now()) d.setDate(d.getDate() + 1)
  return d.getTime() / 1000
}

function timeOf(when: number): string {
  const d = new Date(when * 1000)
  return [d.getHours(), d.getMinutes()].map((n) => String(n).padStart(2, '0')).join(':')
}

/** Asks for a start time and remembers it for the next download. */
export function StartLater({ start, busy, onPick, onClose }: {
  start?: number | null
  busy: boolean
  onPick: (start: number) => void
  onClose: () => void
}) {
  const [time, setTime] = useState(start ? timeOf(start) : (localStorage.getItem(KEY) ?? '01:00'))
  return (
    <Dialog title="Start later" onClose={onClose}>
      <form
        onSubmit={(e) => {
          e.preventDefault()
          localStorage.setItem(KEY, time)
          onPick(next(time))
        }}
      >
        <div className="w-40">
          <Field label="Start time">
            <input type="time" required value={time} onChange={(e) => setTime(e.target.value)} className="field" />
          </Field>
        </div>
        <p className="text-muted mt-3 text-sm">{time ? `Starts ${clock(next(time))}, on this device's clock.` : 'Choose a time.'}</p>
        <div className="mt-5 flex justify-end gap-2">
          <Button onClick={onClose}>Cancel</Button>
          <Button type="submit" look="primary" busy={busy} icon={<Clock size={16} />}>Schedule</Button>
        </div>
      </form>
    </Dialog>
  )
}
