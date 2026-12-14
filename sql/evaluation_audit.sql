begin;
create table if not exists public.evaluation_runs (
    id uuid primary key, kind text not null check (kind in ('retrieval','generation')),
    recorded_at timestamptz not null, report text not null unique,
    config jsonb not null, metrics jsonb not null
);
create table if not exists public.evaluation_events (
    id uuid primary key, run_id uuid not null references public.evaluation_runs(id),
    case_index integer not null, dataset text, query text not null,
    status text not null, metrics jsonb not null, unique(run_id, case_index)
);
-- Match the existing ingestion tables' access model, including publishable-key development setups.
do $$
declare pair text[]; role_name text;
begin
    foreach pair slice 1 in array array[['ingestion_runs','evaluation_runs'],['ingestion_events','evaluation_events']] loop
        if (select relrowsecurity from pg_class where oid = format('public.%I',pair[1])::regclass) then
            execute format('alter table public.%I enable row level security',pair[2]);
        end if;
        foreach role_name in array array['anon','authenticated','service_role'] loop
            execute format('revoke all on public.%I from %I',pair[2],role_name);
            if has_table_privilege(role_name,format('public.%I',pair[1]),'SELECT')
               and has_table_privilege(role_name,format('public.%I',pair[1]),'INSERT')
               and has_table_privilege(role_name,format('public.%I',pair[1]),'UPDATE') then
                execute format('grant select, insert, update on public.%I to %I',pair[2],role_name);
            end if;
        end loop;
    end loop;
end $$;
commit;
