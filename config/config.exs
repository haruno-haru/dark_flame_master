import Config

config :dark_flame_master, :add_backend_on_inspect, config_env() != :test
config :dark_flame_master, :verify_graph, config_env() == :test
