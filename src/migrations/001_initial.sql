-- Enable pgvector extension
create extension if not exists vector;

-- Car Profile table
create table if not exists car_profiles (
  id               uuid primary key default gen_random_uuid(),
  nickname         text not null,
  vin              text unique not null,
  registration     text,
  compliance_year  int,
  make             text not null,
  model            text not null,
  chassis_code     text not null,
  engine_code      text not null,
  displacement_cc  int,
  power_kw         int,
  transmission     text,
  drivetrain       text,
  body_style       text,
  colour           text,
  odometer_km      int,
  fuel_type        text,
  recommended_fuel text,
  tyre_size        text,
  location         text,
  owner_name       text,
  mechanic_name    text,
  mechanic_phone   text,
  avatar_url       text,
  bio              text,
  created_at       timestamptz default now(),
  updated_at       timestamptz default now()
);

-- Documents table (vector store)
create table if not exists documents (
  id          uuid primary key default gen_random_uuid(),
  car_id      uuid references car_profiles(id) on delete cascade,
  namespace   text not null,
  source_url  text,
  title       text,
  content     text not null,
  metadata    jsonb,
  embedding   vector(1024),
  created_at  timestamptz default now()
);

-- Index for ANN search
create index if not exists documents_embedding_idx on documents
  using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

-- Index for car_id + namespace filtering
create index if not exists documents_car_namespace_idx on documents (car_id, namespace);

-- Parts table
create table if not exists parts (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  part_number  text not null,
  description  text,
  supplier     text,
  price_aud    numeric,
  url          text,
  in_stock     boolean,
  updated_at   timestamptz default now()
);

-- Car market price history (for TimesFM forecasting, Phase 2)
create table if not exists car_market_prices (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  source       text not null,
  listing_url  text,
  price_aud    numeric not null,
  odometer_km  int,
  listed_at    date not null,
  recorded_at  timestamptz default now()
);

create index if not exists car_market_prices_car_date_idx on car_market_prices (car_id, listed_at);

-- Parts price history (for TimesFM forecasting, Phase 2)
create table if not exists parts_price_history (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  part_number  text not null,
  supplier     text not null,
  price_aud    numeric not null,
  recorded_at  date not null
);

create index if not exists parts_price_history_car_part_idx on parts_price_history (car_id, part_number, recorded_at);

-- Job cost history (for TimesFM forecasting, Phase 2)
create table if not exists job_cost_history (
  id           uuid primary key default gen_random_uuid(),
  car_id       uuid references car_profiles(id) on delete cascade,
  job_type     text not null,
  mechanic     text,
  parts_cost   numeric,
  labour_cost  numeric,
  total_cost   numeric not null,
  job_date     date not null,
  odometer_km  int,
  notes        text
);

create index if not exists job_cost_history_car_job_idx on job_cost_history (car_id, job_type, job_date);

-- Forecast results cache (for TimesFM outputs, Phase 2)
create table if not exists forecast_results (
  id              uuid primary key default gen_random_uuid(),
  car_id          uuid references car_profiles(id) on delete cascade,
  forecast_type   text not null,
  subject_key     text not null,
  forecast_date   date not null,
  horizon_days    int not null,
  point_forecast  jsonb not null,
  quantile_10     jsonb,
  quantile_90     jsonb,
  context_points  int,
  created_at      timestamptz default now()
);

create index if not exists forecast_results_car_type_idx on forecast_results (car_id, forecast_type, subject_key, forecast_date);

-- RPC function for vector similarity search
create or replace function match_documents(
  query_embedding vector(1024),
  match_count int default 5,
  filter_car_id uuid default null,
  filter_namespace text default null
)
returns table (
  id uuid,
  car_id uuid,
  namespace text,
  source_url text,
  title text,
  content text,
  metadata jsonb,
  embedding vector(1024),
  created_at timestamptz,
  similarity float
) language sql stable
as $$
  select
    documents.id,
    documents.car_id,
    documents.namespace,
    documents.source_url,
    documents.title,
    documents.content,
    documents.metadata,
    documents.embedding,
    documents.created_at,
    1 - (documents.embedding <=> query_embedding) as similarity
  from documents
  where
    (filter_car_id is null or documents.car_id = filter_car_id)
    and (filter_namespace is null or documents.namespace = filter_namespace)
  order by documents.embedding <=> query_embedding
  limit match_count;
$$;
