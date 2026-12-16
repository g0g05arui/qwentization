# Making local quantized models models more energy efficient  

## Reponse to Feedback 

* Your hypothesis is that linear layers are 30% of GPU execution time, but you do not provide any insights to support this claim

This was a rough estimate. We benchmarked gwen 3.8 ud-q4_k_m and measured that (*TODO: add number).

* Half this report is explaining the numerical formats and lacks discussion on why these formats were chosen, and your insights on your expected architectural implications. Is it necessary to evaluate all these numerical formats? why did you pick these formats to evaluate? Do you expect each numerical format to have unique arch implications, or are there ways to run preliminary experiments to identify similar arch implications so you can generalize findings across groups of numerical formats?

We picked these formats because they are used in the llama.cpp, a popular framework to run local llm models. They represent a good variety of formats, and force us to consider a generalized hardware approach.

## Update on problem definition

We want to explore the microarchitectual implications of trying to run llms on local hardware using less energy. The main contributor to energy consumption is reading the weights from memory. (* TODO: Fact check *), thus people run quantized models, which compress the weights using normal and multi level formats. As a target for our investigation we picked the popular GGUF format used in llama.cpp. It is interesting to us because it is widely used by the comunity to run models on local computers, and there are a lot of different quantization formats used which help us get a better idea of the usefullness of our solution.

This is a different direction from out initial direction. We realized that decode of a llm at small batch size is memory bandwidth limited (* TODO: source *) and thus speeding up quantized operations would not speed up the overall throughput. Thus we pick Joules/token as the main metric.



