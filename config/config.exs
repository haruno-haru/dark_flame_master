import Config

config :dark_flame_master, :add_backend_on_inspect, config_env() != :test
