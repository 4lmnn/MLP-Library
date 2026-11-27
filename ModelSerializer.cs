using System.Text.Json;

namespace LibNeuronalNetwork;

internal record LayerDto(
    int[] Shape,
    TypeActivation Activation,
    float[] Weights,
    float[] Biases
);

internal record NetworkDto(
    float Alfa,
    List<LayerDto> Layers
);

public static class ModelSerializer {
  private static readonly JsonSerializerOptions Options = new() {
    WriteIndented = true // Cámbialo a false cuando quieras archivos más ligeros
  };

  public static void Save(NewNeuralNetwork network, string filePath) {
    List<LayerDto> layerDtos = new();

    foreach (var layer in network.Layers) {
      layerDtos.Add(new LayerDto(
          layer.Weights.Shape.ToArray(),
          layer.Activation,
          layer.Weights.ToArray(),
          layer.Biases.ToArray()
      ));
    }

    var dto = new NetworkDto(network.Alfa, layerDtos);
    string json = JsonSerializer.Serialize(dto, Options);
    File.WriteAllText(filePath, json);
  }

  public static NewNeuralNetwork Load(string filePath) {
    string json = File.ReadAllText(filePath);
    var dto = JsonSerializer.Deserialize<NetworkDto>(json)
              ?? throw new InvalidOperationException("No se pudo deserializar el modelo.");

    var network = new NewNeuralNetwork(dto.Alfa);

    foreach (var layerDto in dto.Layers) {
      var weights = new Tensor(layerDto.Weights, layerDto.Shape);
      var biases = new Tensor(layerDto.Biases, new int[] { 1, layerDto.Shape[1] });
      network.Add(new newLayer(weights, biases, layerDto.Activation));
    }

    return network;
  }
}
