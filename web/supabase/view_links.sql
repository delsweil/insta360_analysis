-- Ansichts-Links: Einheiten und Formen für Personen ohne Konto, nur lesen. Einmal im Supabase-SQL-Editor ausführen (wiederholbar). Die Tabelle heißt view_links, weil share_links schon für Spiele-Links benutzt wird.
-- Wer eine Einheit besitzt (oder Admin ist), erzeugt für sie oder ihre Formen einen geheimen Link und kann ihn jederzeit wieder löschen.
-- Gelesen wird nur über die Funktion shared_training_content(token): Sie liefert Einheit, Formen und Skizzen, aber weder Autor noch interne Notizen.

create table if not exists view_links (
  token      text primary key check (token ~ '^[A-Za-z0-9_-]{16,64}$'),
  kind       text not null check (kind in ('session', 'form')),
  target_id  uuid not null,
  created_by uuid not null default auth.uid() references auth.users (id) on delete cascade,
  created_at timestamptz not null default now(),
  unique (kind, target_id)
);

alter table view_links enable row level security;

drop policy if exists "view links: read own" on view_links;
drop policy if exists "view links: create" on view_links;
drop policy if exists "view links: delete own" on view_links;
create policy "view links: read own" on view_links for select using (created_by = auth.uid() or is_admin());
create policy "view links: delete own" on view_links for delete using (created_by = auth.uid() or is_admin());
create policy "view links: create" on view_links for insert with check (
  created_by = auth.uid() and (is_club_coach() or is_admin()) and (
    is_admin()
    or (kind = 'session' and owns_session(target_id))
    or (kind = 'form' and exists (select 1 from session_forms f where f.id = target_id and owns_session(f.session_id)))
  )
);

-- Links verschwinden mit ihrem Ziel.
create or replace function drop_view_links() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  delete from public.view_links where kind = tg_argv[0] and target_id = old.id;
  return old;
end; $$;
drop trigger if exists training_sessions_drop_links on training_sessions;
create trigger training_sessions_drop_links after delete on training_sessions for each row execute function drop_view_links('session');
drop trigger if exists session_forms_drop_links on session_forms;
create trigger session_forms_drop_links after delete on session_forms for each row execute function drop_view_links('form');

create or replace function shared_training_content(p_token text) returns jsonb
language plpgsql stable security definer set search_path = public as $$
declare l public.view_links; res jsonb;
begin
  select * into l from public.view_links where token = p_token;
  if not found then return null; end if;
  if l.kind = 'session' then
    if not exists (select 1 from public.training_sessions where id = l.target_id) then return null; end if;
    select jsonb_build_object(
      'kind', 'session',
      'session', (select to_jsonb(s) - 'created_by' - 'visibility' from public.training_sessions s where s.id = l.target_id),
      'forms', coalesce((select jsonb_agg(to_jsonb(f) - 'library_note' - 'library_source' order by f.position) from public.session_forms f where f.session_id = l.target_id), '[]'::jsonb),
      'scenes', coalesce((select jsonb_agg(to_jsonb(sc) order by sc.position) from public.form_scenes sc join public.session_forms f on f.id = sc.form_id where f.session_id = l.target_id), '[]'::jsonb)
    ) into res;
  else
    if not exists (select 1 from public.session_forms where id = l.target_id) then return null; end if;
    select jsonb_build_object(
      'kind', 'form',
      'session', null,
      'forms', jsonb_build_array((select to_jsonb(f) - 'library_note' - 'library_source' from public.session_forms f where f.id = l.target_id)),
      'scenes', coalesce((select jsonb_agg(to_jsonb(sc) order by sc.position) from public.form_scenes sc where sc.form_id = l.target_id), '[]'::jsonb)
    ) into res;
  end if;
  return res;
end; $$;

revoke all on function shared_training_content(text) from public;
grant execute on function shared_training_content(text) to anon, authenticated;
