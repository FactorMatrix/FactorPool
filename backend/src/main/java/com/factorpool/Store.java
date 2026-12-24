package com.factorpool;
import com.fasterxml.jackson.databind.*;
import com.fasterxml.jackson.databind.node.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Component;
import org.springframework.transaction.PlatformTransactionManager;
import org.springframework.transaction.support.TransactionTemplate;

@Component
public class Store {
  final JdbcTemplate db;
  final ObjectMapper json;
  final TransactionTemplate tx;
  final ScriptResolver scripts;
  final DataClient data;
  @org.springframework.beans.factory.annotation.Value("${factorpool.max-queued:1000}")
  int maxQueued = 1000;

  Store(JdbcTemplate db, ObjectMapper json,
        PlatformTransactionManager manager, ScriptResolver scripts, DataClient data) {
    this.db = db;
    this.json = json;
    this.tx = new TransactionTemplate(manager);
    this.scripts = scripts;
    this.data = data;
  }

  JsonNode parse(String source) {
    try {
      return json.readTree(source);
    } catch (Exception e) {
      throw new IllegalArgumentException("Invalid JSON", e);
    }
  }

  String result(UUID id, ReportSection section) {
    if (!task(id, false).get("status").equals("SUCCEEDED"))
      throw new IllegalStateException("Task has no complete result");
    return db.queryForObject(section.sql(), String.class, id);
  }

  String hash(String source) {
    try {
      return HexFormat.of().formatHex(
          MessageDigest.getInstance("SHA-256").digest(
              source.getBytes(StandardCharsets.UTF_8)));
    } catch (Exception e) {
      throw new IllegalStateException(e);
    }
  }

  ObjectNode factor(JsonNode request) {
    ObjectNode definition = validateDefinition(request);
    return tx.execute(status -> {
      UUID id = definition.hasNonNull("id")
                    ? UUID.fromString(definition.get("id").asText())
                    : UUID.randomUUID();
      db.update("INSERT INTO factors(id,name,description) VALUES (?,?,?) ON "
                    + "CONFLICT (id) DO UPDATE SET "
                    + "name=excluded.name,description=excluded.description",
                id, definition.path("name").asText(),
                definition.path("description").asText(""));
      db.queryForObject("SELECT id FROM factors WHERE id=? FOR UPDATE",
                        UUID.class, id);
      int version =
          db.queryForObject("SELECT coalesce(max(version),0)+1 "
                                + "FROM factor_versions WHERE factor_id=?",
                            Integer.class, id);
      UUID vid = UUID.randomUUID();
      db.update(
          "INSERT INTO "
              + "factor_versions(id,factor_id,version,snapshot,source_hash) "
              + "VALUES (?,?,?,?::jsonb,?)",
          vid, id, version, definition.toString(),
          hash(definition.path("source_code").asText()));
      ObjectNode result = json.createObjectNode();
      result.put("id", id.toString());
      result.put("version_id", vid.toString());
      result.put("version", version);
      return result;
    });
  }

  List<Map<String, Object>> factors() {
    return db.queryForList(
        "SELECT f.*,v.id AS version_id,v.version,v.source_hash,v.created_at "
        + "AS version_at FROM factors f JOIN LATERAL (SELECT * FROM "
        + "factor_versions WHERE factor_id=f.id ORDER BY version DESC LIMIT 1) "
        + "v ON true ORDER BY f.created_at DESC");
  }

  ObjectNode factor(UUID id) {
    var versions = db.queryForList(
        "SELECT id,version,snapshot::text,source_hash,created_at FROM "
            + "factor_versions WHERE factor_id=? ORDER BY version DESC",
        id);
    if (versions.isEmpty())
      throw new NoSuchElementException("Factor not found");
    ObjectNode out = json.createObjectNode();
    out.put("id", id.toString());
    out.set("versions", json.valueToTree(versions));
    out.set("latest", parse((String)versions.get(0).get("snapshot")));
    return out;
  }

  UUID enqueue(JsonNode request, UUID batch) {
    ObjectNode normalized = validateDefinition(request);
    validate(normalized);
    return tx.execute(status -> insertTask(normalized, batch, null));
  }

  UUID insertTask(ObjectNode normalized, UUID batch, String defaultSnapshot) {
    db.execute("SELECT pg_advisory_xact_lock(194736281)");
    Integer queued = db.queryForObject("SELECT count(*) FROM research_tasks WHERE status='QUEUED'", Integer.class);
    if (queued != null && queued >= maxQueued)
      throw new IllegalStateException("Research queue is full");
    ObjectNode pinned = normalized.deepCopy();
    pinned.set("data", pinMarketData(normalized.path("data"), defaultSnapshot));

    // Persist unified 3-group effective_config (settings / data / factor)
    ObjectNode effective = json.createObjectNode();
    effective.set("settings", pinned.path("settings").deepCopy());
    ObjectNode effectiveData = pinned.has("user_data") && pinned.path("user_data").isObject()
        ? (ObjectNode)pinned.path("user_data").deepCopy()
        : json.createObjectNode();
    if (!effectiveData.has("fields"))
      effectiveData.set("fields", pinned.path("data").has("fields")
          ? pinned.path("data").path("fields").deepCopy()
          : json.createObjectNode());
    if (pinned.path("data").has("snapshot_id"))
      effectiveData.set("snapshot_id", pinned.path("data").get("snapshot_id").deepCopy());
    effective.set("data", effectiveData);
    effective.set("factor", pinned.path("factor_params").deepCopy());
    pinned.set("effective_config", effective);

    UUID id = UUID.randomUUID();
    db.update("INSERT INTO research_tasks(id,batch_id,name,snapshot,status) "
                  + "VALUES (?,?,?,?::jsonb,'QUEUED')",
              id, batch, pinned.path("name").asText(), pinned.toString());
    return id;
  }

  ObjectNode pinMarketData(JsonNode data) {
    return pinMarketData(data, null);
  }

  ObjectNode pinMarketData(JsonNode data, String defaultSnapshot) {
    if (!data.isObject())
      throw new IllegalArgumentException("data is required");
    ObjectNode pinned = data.deepCopy();
    if (!data.path("provider").asText().equals("market_matrix"))
      return pinned;
    String requested = data.path("snapshot_id").asText("");
    if (data.has("snapshot_id") &&
        (!data.get("snapshot_id").isTextual() || requested.isBlank()))
      throw new IllegalArgumentException("snapshot_id must be a nonempty string");
    if (requested.isBlank() && defaultSnapshot != null) {
      pinned.put("snapshot_id", defaultSnapshot);
      return pinned;
    }
    var snapshot = this.data.snapshot(requested);
    if (snapshot == null)
      throw new IllegalArgumentException(requested.isBlank()
          ? "No market matrix snapshot is available. Import a snapshot explicitly first; tasks never import or refresh market data."
          : "Market matrix snapshot does not exist: " + requested);
    pinned.put("snapshot_id", snapshot.path("snapshot_id").asText());
    return pinned;
  }

  Map<String, Object> batch(JsonNode request) {
    if (!request.path("factors").isArray() || request.path("factors").isEmpty() ||
        request.path("factors").size() > 100)
      throw new IllegalArgumentException("Select 1..100 factors");
    return tx.execute(status -> {
      for (var fields = request.fieldNames(); fields.hasNext();) {
        String field = fields.next();
        if (!Set.of("factors", "workspace_config").contains(field))
          throw new IllegalArgumentException("Unsupported batch field: " + field);
      }
      if (request.has("workspace_config") && !request.get("workspace_config").isObject())
        throw new IllegalArgumentException("workspace_config must be an object");
      List<ObjectNode> definitions = new ArrayList<>();
      for (JsonNode fid : request.path("factors")) {
        JsonNode saved = factor(UUID.fromString(fid.asText())).path("latest");
        ObjectNode definition = json.createObjectNode()
            .put("name", saved.path("name").asText())
            .put("source_code", saved.path("source_code").asText());
        ObjectNode workspace = saved.has("workspace_config")
            ? saved.path("workspace_config").deepCopy() : json.createObjectNode();
        if (request.has("workspace_config"))
          overlay(workspace, request.path("workspace_config"));
        if (saved.has("workspace_config") || request.has("workspace_config"))
          definition.set("workspace_config", workspace);
        definitions.add(validateDefinition(definition));
      }
      ObjectNode config = request.deepCopy();
      String defaultSnapshot = null;
      for (ObjectNode definition : definitions)
        validate(definition);
      if (definitions.stream().anyMatch(value -> value.path("data").path("provider").asText().equals("market_matrix")
                                                && !value.path("data").has("snapshot_id"))) {
        defaultSnapshot = pinMarketData(json.createObjectNode().put("provider", "market_matrix"))
                              .path("snapshot_id").asText();
        config.put("default_snapshot_id", defaultSnapshot);
      }
      UUID id = UUID.randomUUID();
      db.update("INSERT INTO research_batches(id,config) VALUES (?,?::jsonb)", id, config.toString());
      List<UUID> tasks = new ArrayList<>();
      for (ObjectNode definition : definitions)
        tasks.add(insertTask(definition, id, defaultSnapshot));
      return Map.of("id", id, "tasks", tasks);
    });
  }

  ObjectNode marketSource() {
    ObjectNode source = json.createObjectNode();
    source.put("id", "market_matrix");
    source.put("name", "PostgreSQL 行情矩阵 · 只读快照");
    source.put("default", true);
    source.put("synthetic", false);
    source.set("frequency", json.valueToTree(List.of("1d", "1m", "5m", "15m", "30m", "60m")));
    source.set("adjustment", json.valueToTree(List.of("raw")));
    var row = data.snapshot("");
    source.put("available", row != null);
    if (row == null) {
      source.put("message", "暂无行情矩阵快照，可直接通过通用数据目录 (FQDB/Parquet) 运行");
      return source;
    }
    var dates = row.path("dates");
    var symbols = row.path("symbols");
    ObjectNode snapshot = json.createObjectNode();
    snapshot.put("id", row.path("snapshot_id").asText());
    snapshot.put("date_count", dates.size());
    snapshot.put("symbol_count", symbols.size());
    if (!dates.isEmpty()) {
      snapshot.set("date_start", dates.get(0));
      snapshot.set("date_end", dates.get(dates.size() - 1));
    }
    snapshot.set("symbols", symbols);
    snapshot.set("fields", row.path("fields"));
    snapshot.set("manifest", row.path("manifest"));
    snapshot.put("created_at", row.path("created_at").asText());
    source.set("snapshot", snapshot);
    return source;
  }

  static void overlay(ObjectNode target, JsonNode supplied) {
    supplied.fields().forEachRemaining(field -> {
      String key = field.getKey();
      JsonNode value = field.getValue();
      if (value.isObject() && target.path(key).isObject())
        overlay((ObjectNode)target.get(key), value);
      else
        target.set(key, value.deepCopy());
    });
  }

  ObjectNode validateDefinition(JsonNode r) {
    if (!r.isObject() || r.path("name").asText().isBlank() ||
        r.path("source_code").asText().isBlank() ||
        r.path("source_code").asText().length() > 131072)
      throw new IllegalArgumentException(
          "A name and source_code (max 128 KiB) are required");
    for (var fields = r.fieldNames(); fields.hasNext();) {
      String field = fields.next();
      if (!Set.of("name", "source_code", "workspace_config", "id").contains(field))
        throw new IllegalArgumentException("Unsupported factor definition field: " + field);
    }
    ObjectNode normalized = r.deepCopy();
    normalized.setAll(scripts.resolve(r.path("source_code").asText(), r.get("workspace_config")));
    normalized.remove("effective_config");
    validate(normalized);
    return normalized;
  }

  static void validate(JsonNode r) {
    var s = r.path("settings");
    var d = r.path("data");
    var a = r.path("analysis");
    if (!s.isObject() || !d.isObject() || !a.isObject())
      throw new IllegalArgumentException("settings, data and analysis are required");
    var start = java.time.LocalDate.parse(s.path("start_date").asText());
    var end = java.time.LocalDate.parse(s.path("end_date").asText());
    if (end.isBefore(start))
      throw new IllegalArgumentException("End precedes start");
    if (!Set.of("catalog", "fqdb", "parquet", "fixture", "market_matrix")
             .contains(d.path("provider").asText("catalog")))
      throw new IllegalArgumentException("Unknown provider");
    if (!Set.of("1d", "1m", "5m", "15m", "30m", "60m")
             .contains(s.path("frequency").asText("1d")))
      throw new IllegalArgumentException("Unsupported frequency");
    int delay = s.path("delay").asInt(-1);
    int decay = s.path("decay").asInt(-1);
    if (delay < 0 || delay > 512)
      throw new IllegalArgumentException("settings.delay must be in 0..512");
    if (decay < 0 || decay > 512)
      throw new IllegalArgumentException("settings.decay must be in 0..512");
    double truncation = s.path("truncation").asDouble(-1);
    if (!Double.isFinite(truncation) || truncation < 0 || truncation > 1)
      throw new IllegalArgumentException("settings.truncation must be in 0..1");
    if (!Set.of("MARKET", "NONE").contains(s.path("neutralization").asText("MARKET")))
      throw new IllegalArgumentException("settings.neutralization must be MARKET or NONE");
  }

  Map<String, Object> task(UUID id, boolean snapshot) {
    String columns =
        "id,batch_id,name,status,error,created_at,started_at,finished_at" +
        (snapshot ? ",snapshot::text" : "");
    var rows = db.queryForList(
        "SELECT " + columns + " FROM research_tasks WHERE id=?", id);
    if (rows.isEmpty())
      throw new NoSuchElementException("Task not found");
    var out = rows.get(0);
    if (snapshot)
      out.put("snapshot", parse((String)out.get("snapshot")));
    return out;
  }
}
