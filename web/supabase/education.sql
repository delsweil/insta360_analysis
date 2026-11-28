-- Ausbildung: modules with videos, slides, links and text for coaches. Run once in the Supabase SQL editor.
-- Every coach and admin of the club can read published modules; only admins write, and only admins see drafts.

create or replace function is_admin() returns boolean
language sql stable security definer set search_path = public as $$
  select exists (select 1 from public.user_roles r where r.user_id = auth.uid() and r.role = 'admin');
$$;

create table if not exists education_modules (
  id         uuid primary key default gen_random_uuid(),
  title      text not null default 'Neues Modul',
  summary    text not null default '',
  position   integer not null default 0,
  published  boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists education_items (
  id         uuid primary key default gen_random_uuid(),
  module_id  uuid not null references education_modules (id) on delete cascade,
  position   integer not null default 0,
  kind       text not null default 'video' check (kind in ('video', 'slides', 'link', 'text')),
  title      text not null default '',
  url        text not null default '',   -- YouTube link for videos, PDF or page address for slides and links
  body       text not null default '',   -- description or the text itself
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
create index if not exists education_items_module_idx on education_items (module_id, position);

create or replace function touch_updated_at() returns trigger
language plpgsql as $$ begin new.updated_at := now(); return new; end; $$;
drop trigger if exists education_modules_touch on education_modules;
create trigger education_modules_touch before update on education_modules for each row execute function touch_updated_at();
drop trigger if exists education_items_touch on education_items;
create trigger education_items_touch before update on education_items for each row execute function touch_updated_at();

alter table education_modules enable row level security;
alter table education_items enable row level security;

drop policy if exists "edu modules: read" on education_modules;
drop policy if exists "edu modules: write" on education_modules;
create policy "edu modules: read" on education_modules for select using ((published and is_club_coach()) or is_admin());
create policy "edu modules: write" on education_modules for all using (is_admin()) with check (is_admin());

drop policy if exists "edu items: read" on education_items;
drop policy if exists "edu items: write" on education_items;
create policy "edu items: read" on education_items for select using (
  is_admin() or (is_club_coach() and exists (select 1 from education_modules m where m.id = module_id and m.published))
);
create policy "edu items: write" on education_items for all using (is_admin()) with check (is_admin());
