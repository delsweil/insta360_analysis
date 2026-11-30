-- Spielmodell: eine Seite pro Konzept (Erklärung, Bilder, Videos, Coaching Points). Einmal im Supabase-SQL-Editor ausführen.
-- Lesen: Trainerinnen und Trainer sehen veröffentlichte Seiten, Admins sehen alles. Schreiben: nur Admins.
-- Voraussetzung: education.sql wurde schon ausgeführt (is_admin, touch_updated_at).

create table if not exists concept_pages (
  concept_id text primary key,            -- stabile ID aus lib/gameModel.ts, z. B. bb-k-dritter
  summary    text not null default '',
  published  boolean not null default false,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

create table if not exists concept_items (
  id         uuid primary key default gen_random_uuid(),
  concept_id text not null references concept_pages (concept_id) on delete cascade,
  position   integer not null default 0,
  kind       text not null default 'text' check (kind in ('text', 'image', 'form', 'video', 'slides', 'link')),
  title      text not null default '',
  url        text not null default '',
  body       text not null default '',
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);
-- falls die Tabelle schon aus einer früheren Version existiert: Art "form" (Skizze/Animation aus dem Editor) erlauben
alter table concept_items drop constraint if exists concept_items_kind_check;
alter table concept_items add constraint concept_items_kind_check check (kind in ('text', 'image', 'form', 'video', 'slides', 'link'));

create index if not exists concept_items_idx on concept_items (concept_id, position);

drop trigger if exists concept_pages_touch on concept_pages;
create trigger concept_pages_touch before update on concept_pages for each row execute function touch_updated_at();
drop trigger if exists concept_items_touch on concept_items;
create trigger concept_items_touch before update on concept_items for each row execute function touch_updated_at();

alter table concept_pages enable row level security;
alter table concept_items enable row level security;

drop policy if exists "concept pages: read" on concept_pages;
drop policy if exists "concept pages: write" on concept_pages;
create policy "concept pages: read" on concept_pages for select using ((published and is_club_coach()) or is_admin());
create policy "concept pages: write" on concept_pages for all using (is_admin()) with check (is_admin());

drop policy if exists "concept items: read" on concept_items;
drop policy if exists "concept items: write" on concept_items;
create policy "concept items: read" on concept_items for select using (
  is_admin() or (is_club_coach() and exists (select 1 from concept_pages p where p.concept_id = concept_items.concept_id and p.published))
);
create policy "concept items: write" on concept_items for all using (is_admin()) with check (is_admin());
