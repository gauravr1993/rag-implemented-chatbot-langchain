begin;

create table if not exists public.ingestion_runs (
    id uuid primary key,
    started_at timestamptz not null,
    finished_at timestamptz,
    status text not null check (status in ('running', 'completed', 'failed')),
    added integer not null default 0,
    updated integer not null default 0,
    deleted integer not null default 0,
    skipped integer not null default 0,
    error text
);

create table if not exists public.ingestion_events (
    id uuid primary key,
    run_id uuid not null references public.ingestion_runs(id),
    occurred_at timestamptz not null,
    doc_id uuid not null,
    file_path text,
    action text not null check (action in ('added', 'updated', 'deleted', 'failed')),
    error text
);

create index if not exists ingestion_events_doc_time
    on public.ingestion_events (doc_id, occurred_at desc);
create index if not exists ingestion_events_run on public.ingestion_events (run_id);

alter table public.ingestion_runs enable row level security;
alter table public.ingestion_events enable row level security;
revoke all on public.ingestion_runs, public.ingestion_events from public, anon, authenticated;
grant select, insert, update on public.ingestion_runs, public.ingestion_events to service_role;

commit;
