import { type FormEvent, useState } from 'react'
import { api, queryClient } from '../api'
import { Brand } from '../App'
import { Button, Field } from '../ui'

export function Login({ setup }: { setup: boolean }) {
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function submit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault()
    const form = new FormData(e.currentTarget)
    if (setup && form.get('password') !== form.get('again')) return setError('The two passwords are different.')
    setBusy(true)
    setError('')
    try {
      await api(setup ? '/auth/setup' : '/auth/login', 'POST', { username: form.get('username'), password: form.get('password') })
      await queryClient.invalidateQueries({ queryKey: ['auth'] })
    } catch (e) {
      setError((e as Error).message)
      setBusy(false)
    }
  }

  return (
    <main className="mx-auto flex min-h-dvh max-w-sm flex-col justify-center px-6 py-10">
      <Brand />
      <h1 className="mt-8 text-2xl font-semibold tracking-tight">{setup ? 'Create the admin account' : 'Sign in'}</h1>
      {setup && <p className="text-muted mt-2 text-sm">This account manages downloads, users and settings. You can add more people later.</p>}
      <form onSubmit={submit} className="mt-6 space-y-4">
        <Field label="Username">
          <input name="username" className="field" autoComplete="username" autoCapitalize="none" required autoFocus maxLength={64} />
        </Field>
        <Field label="Password" hint={setup && 'At least 8 characters.'}>
          <input name="password" type="password" className="field" autoComplete={setup ? 'new-password' : 'current-password'} required minLength={setup ? 8 : undefined} />
        </Field>
        {setup && (
          <Field label="Password again">
            <input name="again" type="password" className="field" autoComplete="new-password" required />
          </Field>
        )}
        {error && <p role="alert" className="text-bad text-sm">{error}</p>}
        <Button type="submit" look="primary" busy={busy} className="h-10 w-full">{setup ? 'Create account' : 'Sign in'}</Button>
      </form>
    </main>
  )
}
