-- Videos an Übungen / Formen, mit Markierungen (Zeichnung + Text zu einem Zeitpunkt).
-- Im Supabase-SQL-Editor einmal ausführen. Voraussetzung: training_sessions.sql, library.sql, view_links.sql.

create table if not exists form_videos (
  id         uuid primary key default gen_random_uuid(),
  form_id    uuid not null references session_forms (id) on delete cascade,
  position   integer not null default 0,
  url        text not null,
  title      text not null default '',
  -- Liste von { id, t, end, shapes, text, pause } (shapes wie bei annotations.shapes)
  notes      jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists form_videos_form_idx on form_videos (form_id, position);

drop trigger if exists form_videos_touch on form_videos;
create trigger form_videos_touch before update on form_videos for each row execute function touch_updated_at();

alter table form_videos enable row level security;
drop policy if exists "videos: read" on form_videos;
drop policy if exists "videos: write" on form_videos;
create policy "videos: read" on form_videos for select using (can_read_form(form_id));
create policy "videos: write" on form_videos for all
  using (form_is_editable(form_id)) with check (form_is_editable(form_id));

-- Der Freigabelink liefert die Videos mit.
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
      'scenes', coalesce((select jsonb_agg(to_jsonb(sc) order by sc.position) from public.form_scenes sc join public.session_forms f on f.id = sc.form_id where f.session_id = l.target_id), '[]'::jsonb),
      'videos', coalesce((select jsonb_agg(to_jsonb(fv) order by fv.position) from public.form_videos fv join public.session_forms f on f.id = fv.form_id where f.session_id = l.target_id), '[]'::jsonb)
    ) into res;
  else
    if not exists (select 1 from public.session_forms where id = l.target_id) then return null; end if;
    select jsonb_build_object(
      'kind', 'form',
      'session', null,
      'forms', jsonb_build_array((select to_jsonb(f) - 'library_note' - 'library_source' from public.session_forms f where f.id = l.target_id)),
      'scenes', coalesce((select jsonb_agg(to_jsonb(sc) order by sc.position) from public.form_scenes sc where sc.form_id = l.target_id), '[]'::jsonb),
      'videos', coalesce((select jsonb_agg(to_jsonb(fv) order by fv.position) from public.form_videos fv where fv.form_id = l.target_id), '[]'::jsonb)
    ) into res;
  end if;
  return res;
end; $$;


revoke all on function shared_training_content(text) from public;
grant execute on function shared_training_content(text) to anon, authenticated;
